"""Supplementary external evidence/approval gate. Does not alter frozen aggregate or thresholds."""
import argparse,hashlib,json,zipfile,gzip,io,copy
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parents[1];D=Path(__file__).parent;P=W/'r203-course-batched';A=P/'archives'
H=lambda b:hashlib.sha256(b).hexdigest()
sha=lambda p:H(p.read_bytes())
read=lambda p:json.loads(p.read_bytes())
AGG='4786b4974c3d981b29e6bf8e4c8211c677ee5322f12f3bbc536eb07cc2cbadb5'
REG='462be8876a74fd2d9386d8e86b2951080ffa4ba2dc2aea10d649c506463d5ba8'
AUTH='96cf55527992ac29f714d3e4c2992b9d415ed6983ac85053a7c587c340605607'
RECOVERY='4f71f607530b3c555f57618f277c14a860a985d579406230d1b1bad729de501e'
APP={0:'e870a78133fe544beaf33512ef420318c34ddf49b00a0697de74a3a1a9daffc8',1:'7de798e4eb8758c29d8baf4969d2e60d9a335ee8df431aa470f435e7ac8284c8'}
def need(cond,msg):
 if not cond:raise ValueError(msg)
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def roster(reg):
 keys=reg['keys'];stages=reg['stages']
 need(len(keys)==48==len({x['key'] for x in keys}) and len(stages)==6 and all(len(s['keys'])==8 for s in stages),'exact 48/6/8 roster')
 need([x['key'] for x in keys]==[k for s in stages for k in s['keys']],'fixed stage roster')
 return {x['key']:x for x in keys}
def approval(i,a,reg,previous,actual_sha):
 if i in APP:need(actual_sha==APP[i],'historical approval SHA')
 need(a['approved'] is True and a['stage']==i and a['registration_sha']==REG and a['authorization_sha']==AUTH and a['roster']==reg['stages'][i],'actual approval fields')
 if i==0:need(a['previous_archive_receipt_sha'] is None,'stage0 previous')
 else:
  need(a['previous_archive_receipt_sha']==previous['verified_sha'] and a['previous_manifest_sha']==previous['manifest_sha'] and a['previous_independent_report_sha']==previous['report_sha'] and a['previous_independent_path']==f'r203-stage{i-1}-independent/report.json','prior real chain')
 if i>=2:need(a['runtime_recovery_independent_sha']==RECOVERY and a['runtime_recovery_independent_path']=='r203-runtime-recovery-independent/report.json' and sha(W/a['runtime_recovery_independent_path'])==RECOVERY,'real recovery gate')
def producer(r,auth):need(r['producer']==auth['producer']['identity'],'complete locked producer identity')
def anchor(i,anchors):
 x=anchors.get(str(i))
 need(x is not None,'missing external independent anchor')
 need(set(x)=={'report_sha','verified_sha','zip_sha','library_id','independent_library_id'} and all(isinstance(x[k],str) and len(x[k])==64 and all(c in '0123456789abcdef' for c in x[k]) for k in ('report_sha','verified_sha','zip_sha')) and all(x[k].startswith('libfile_') for k in ('library_id','independent_library_id')),'malformed external anchor')
 return x
def check(i,anc,reg,auth,keys,prev):
 mpath=A/f'stage-{i}-manifest.json';vp=A/f'stage-{i}-verified.json';zp=A/f'stage-{i}.zip';ip=W/f'r203-stage{i}-independent/report.json';ap=P/f'approval-stage-{i}.json'
 approval(i,read(ap),reg,prev,sha(ap))
 need(sha(vp)==anc['verified_sha'] and sha(ip)==anc['report_sha'] and sha(zp)==anc['zip_sha'],'externally pinned actual stage hashes')
 m,v,r=map(read,(mpath,vp,ip));retr=(P/v['download_path']).resolve()
 need(retr.is_relative_to(A.resolve()) and sha(retr)==anc['zip_sha'] and v['library_id']==anc['library_id'] and v['zip_sha']==anc['zip_sha'] and v['library_verified'] is True and v['complete'] is True and r['independent_pass'] is True,'real Library-returned stage archive')
 need(r['manifest_sha']==v['manifest_sha']==sha(mpath) and r['archive_receipt_sha']==sha(vp) and r['registered_stage_keys']==reg['stages'][i]['keys'] and m['roster']==v['roster']==reg['stages'][i],'exact report chain')
 facts=[];idsall=set()
 with zipfile.ZipFile(zp) as z:
  for name in reg['stages'][i]['keys']:
   k=keys[name];hero=k['hero'];folder='g0/'+name
   b=z.read(folder+'/receipt.json');receipt=json.loads(b);producer(receipt,auth)
   fpath=ip.parent/(name+'.json');need(sha(fpath)==r['files'][name],'externally pinned independent member')
   f=read(fpath);need(receipt['key']==f['key']==k and receipt['terminal'] is True and f['independent_original_c_replay'] is True and f['receipt_sha']==H(b),'actual receipt scope and independent provenance')
   lb=z.read(folder+'/learner.npz');need(H(lb)==receipt['learner_sha'],'actual learner SHA')
   with np.load(io.BytesIO(lb),allow_pickle=False) as d:ids=d['row_id'].tolist();chosen=d['chosen'].tolist();ticks=d['tick'].tolist();seats=d['seat'].tolist()
   need(ids==receipt['row_ids'] and len(set(ids))==len(ids)==len(receipt['root_files']) and not idsall.intersection(ids),'owned unique IDs');idsall.update(ids)
   ev=receipt['events'];own={}
   for e in ev:
    if e['owner']==hero and e['victim']==1-hero:own.setdefault(e['projectile_id'],e)
   seen=set()
   def trace(j):
    q=receipt['root_files'][j];blob=z.read(folder+'/'+q['json']);raw=gzip.decompress(blob);need(H(blob)==q['json_sha'] and H(raw)==q['trace_transport']['raw_sha'],'raw root transport')
    t=json.loads(raw);ident=dict(scope='R203-course-row-v1',generation=k['generation'],game=name,map=k['map_sha'],seed=k['seed'],seat=hero,tick=t['tick'],producer=receipt['producer'],root=t['before_sha'])
    need(H(canon(ident))==ids[j] and ticks[j]==t['tick']==j*4 and seats[j]==hero and t['producer']==receipt['producer'] and t['real_seats']==[hero],'exact birth/hit root scope identity')
    return t
   for x in f['first_attributed_enemy_hit_by_own_projectile']:
    pid=x['projectile_id'];j=x['birth_root_tick']//4;l=x['hit_root_tick']//4
    need(pid not in seen and pid in own and 0<=j<len(ids) and 0<=l<len(ids) and x['owner']==hero and x['victim']==1-hero and x['actual_emitted'] is True and x['actual_first_enemy_hp_hit'] is True and x['birth_row_id']==ids[j],'owned attributed unique projectile')
    bt,ht=trace(j),trace(l);need(x['birth_root_tick']==bt['tick'] and x['hit_root_tick']==ht['tick'] and bt['tick']<=x['birth_tick']<bt['tick']+4 and ht['tick']<=x['hit_tick']<ht['tick']+4 and x['birth_tick']<=x['hit_tick']==own[pid]['tick'] and bt['emitted'][hero]>0 and chosen[j]>=8 and chosen[j]%2==0 and own[pid] in ht['events'],'birth row actually fired, independent attributed hit event')
    seen.add(pid)
   need(seen==set(own),'all actual attributed enemy hits covered')
   facts.append(dict(key=name,rows=len(ids),receipt_sha=H(b),attributed_projectiles=len(seen)))
 return dict(stage=i,report_sha=sha(ip),verified_sha=sha(vp),manifest_sha=sha(mpath),approval_sha=sha(ap),zip_sha=sha(zp),library_id=anc['library_id'],independent_library_id=anc['independent_library_id'],games=facts)
def main():
 p=argparse.ArgumentParser();p.add_argument('--anchors',required=True);p.add_argument('--aggregate',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 need(sha(W/'r203-final-teacher-aggregate/aggregate.py')==AGG and sha(P/'registration.json')==REG and sha(P/'authorization-g0.json')==AUTH,'frozen source/registration/auth')
 reg=read(P/'registration.json');auth=read(P/'authorization-g0.json');keys=roster(reg);anchorfile=Path(a.anchors);anchors=read(anchorfile);initial=read(D/'initial-anchors.json');need(sha(D/'initial-anchors.json')=='1577e1ba2448170fd0f1012b0dce83f2d0fc793f43514dc394028433e3c1a390','initial anchor file SHA')
 need(all(anchors.get(k)==v for k,v in initial.items()),'immutable initial external anchors')
 agg=read(Path(a.aggregate));need(agg['source_sha']==AGG and agg['pins']['registration.json']==REG and agg['pins']['authorization-g0.json']==AUTH and agg['fixed_total_games']==48,'fixed aggregate source')
 done=[];pending=[]
 for i in range(6):
  try:done.append(check(i,anchor(i,anchors),reg,auth,keys,done[-1] if done else None))
  except (ValueError,KeyError,FileNotFoundError) as e:pending.append(dict(stage=i,reason=str(e)));break
 complete=len(done)==6 and sum(len(x['games']) for x in done)==48
 if complete:
  need(len(agg['completed_stages'])==6 and agg['facts']['status'] in ('PASS','FAIL') and agg['actual_verified_games']==48 and agg['facts']['complete'] is True and {x['key'] for x in agg['rows']}==set(keys) and len(agg['rows'])==48,'exact full aggregate roster')
  for s,t in zip(done,agg['completed_stages']):need(s['report_sha']==t['report_sha'] and s['verified_sha']==t['verified_sha'] and s['zip_sha']==t['archive_sha'],'aggregate actual stage binding')
 neg=[]
 def reject(name,fn):
  try:fn()
  except ValueError:neg.append(name)
  else:raise AssertionError(name)
 reject('wrong producer',lambda:producer({'producer':{}},auth))
 reject('wrong approval',lambda:approval(0,read(P/'approval-stage-0.json'),reg,None,'0'*64))
 reject('missing external anchor',lambda:anchor(5,{}))
 bad=copy.deepcopy(reg);bad['keys'][1]=bad['keys'][0];reject('duplicate roster',lambda:roster(bad))
 out=dict(source_sha=sha(Path(__file__)),anchors_sha=sha(anchorfile),aggregate_sha=sha(Path(a.aggregate)),verified_stages=done,pending=pending,status=('PASS' if agg['facts']['status']=='PASS' else 'FAIL') if complete else 'INCOMPLETE',complete=complete,negative_fixtures=neg,scope='External anchors supplied independently, no physical birth re-simulation; exact externally bound independent birth claims checked against real emitted root and actual hit event. No writer or optimizer.')
 Path(a.out).write_text(json.dumps(out,indent=2)+'\n');print(out['status'],len(done),sum(len(x['games']) for x in done),neg)
if __name__=='__main__':main()
