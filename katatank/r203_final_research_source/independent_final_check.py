import hashlib,collections,json,zipfile,io
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parents[1];D=Path(__file__).parent;P=W/'r203-course-batched';A=P/'archives';H=lambda b:hashlib.sha256(b).hexdigest();sha=lambda p:H(p.read_bytes());read=lambda p:json.loads(p.read_bytes())
paths={'aggregate':'r203-final-teacher-aggregate/final48.json','chain':'r203-approval-chain-independent/final48-chain.json','anchors':'r203-approval-chain-independent/anchors-final48.json','next':'r203-post-course-next/final48-next.json'}
expected=['07b898cfbad32b77f49ce1579a56a367978e0a526eede2a7909991563a62fb48','70b151707795429d97f8ac9d7160c0819b760d140a5a65921d8660b558f0c13c','5dbf9940bc16588f5fcccdce542c6813d49d10b5345ab10d924fe2f6312035ce','5346eb6e98a4a726f7ac80325ec4bceb0f8ef2b3e3293f06b89b9b70b0467a29']
for (k,p),s in zip(paths.items(),expected):assert sha(W/p)==s
R,C,E,N=[read(W/p) for p in paths.values()];reg=read(P/'registration.json');auth=read(P/'authorization-g0.json');keys={k['key']:k for k in reg['keys']};assert len(keys)==48; rows={x['key']:x for x in R['rows']};assert set(rows)==set(keys) and len(R['rows'])==48
obs={};allids=set();pairs={};stages=[];excluded=[];prev=None
for i in range(6):
 a=E[str(i)];c=C['verified_stages'][i];s=R['completed_stages'][i];ip=W/f'r203-stage{i}-independent/report.json';vp=A/f'stage-{i}-verified.json';mp=A/f'stage-{i}-manifest.json';zp=A/f'stage-{i}.zip';ap=P/f'approval-stage-{i}.json';v=read(vp);r=read(ip);approval=read(ap)
 assert sha(ip)==a['report_sha']==c['report_sha']==s['report_sha'] and sha(vp)==a['verified_sha']==c['verified_sha']==s['verified_sha'] and sha(zp)==a['zip_sha']==c['zip_sha']==s['archive_sha']==sha(P/v['download_path']) and v['library_id']==a['library_id']==c['library_id']
 assert c['independent_library_id']==a['independent_library_id'] and sha(mp)==c['manifest_sha']==s['manifest_sha'] and sha(ap)==c['approval_sha']
 assert approval['approved'] and approval['stage']==i and approval['registration_sha']==sha(P/'registration.json') and approval['authorization_sha']==sha(P/'authorization-g0.json') and approval['roster']==reg['stages'][i]
 if i: assert approval['previous_archive_receipt_sha']==prev['verified_sha'] and approval['previous_manifest_sha']==prev['manifest_sha'] and approval['previous_independent_report_sha']==prev['report_sha']
 else:assert approval['previous_archive_receipt_sha'] is None
 if i>=2:assert approval['runtime_recovery_independent_sha']==sha(W/'r203-runtime-recovery-independent/report.json')
 count=collections.Counter();roster=reg['stages'][i]['keys'];assert roster==[x['key'] for x in c['games']] and r['registered_stage_keys']==roster
 with zipfile.ZipFile(zp) as z:
  for name in roster:
   k=keys[name]; x=rows[name];h=k['hero'];other=1-h;arm=k['mode'];o=obs.setdefault(arm,collections.Counter());p=f'g0/{name}/';b=z.read(p+'receipt.json');receipt=json.loads(b);assert receipt['producer']==auth['producer']['identity'] and receipt['key']==k and H(b)==x['receipt_sha'];fpath=ip.parent/(name+'.json');assert sha(fpath)==r['files'][name];f=read(fpath)
   lb=z.read(p+'learner.npz');assert H(lb)==x['learner_sha']
   with np.load(io.BytesIO(lb),allow_pickle=False) as d:
    ids=d['row_id'].tolist();assert ids==x['row_ids'] and len(set(ids))==len(ids) and not allids.intersection(ids);allids.update(ids)
    pos=set(np.asarray(ids)[np.logical_and.reduce((d['legal'][:,8::2],d['search_visits'][:,8::2]>0,d['target_int16'][:,8::2]>0)).any(1)].tolist());assert pos==set(x['positive_fire_ids'])
   ev=receipt['events'];own=[e for e in ev if e['owner']==e['victim']==h];enemyself=sum(e['owner']==e['victim']==other for e in ev);reflect=sum(e['bounces_before_damage']>0 for e in own)
   clean=receipt['points'][h]==100 and f['hero_hp']>0 and f['enemy_hp']==0 and not own and not f['enemy_storm_hits'] and not enemyself and any(e['owner']==h and e['victim']==other and e['bounces_before_damage']==0 and e['tick']==receipt['terminal_tick']-1 for e in ev)
   assert clean==x['clean_active'] and reflect==x['reflection']; first=f['first_own_injury_root_tick']; strict={q['birth_row_id'] for q in f['first_attributed_enemy_hit_by_own_projectile'] if first is None or max(q['birth_root_tick'],q['hit_root_tick'])<first};assert strict==set(x['strict_hit_ids'])
   if receipt['points'][h]==100 and not clean:excluded.append(dict(key=name,enemy_self=enemyself,enemy_storm=f['enemy_storm_hits']))
   n=dict(games=1,clean=clean,strong=clean and k['opponent']=='strong',positive=len(pos) if clean else 0,positive_games=bool(pos) and clean,strict=len(strict),reflection=reflect,rows=len(ids),wins=receipt['points'][h]==100)
   o.update(n);count.update({arm+'_'+key:value for key,value in n.items()});pairs.setdefault((i,h,k['opponent'],k['seed'],k['map_sha']),{})[arm]=clean
 stages.append(dict(stage=i,counts=dict(count),report_sha=sha(ip),approval_sha=sha(ap),zip_sha=sha(zp)));prev=c
layout=collections.Counter();strong=0
for key,val in pairs.items():
 assert set(val)=={'guide','control'};delta=int(val['guide'])-int(val['control']);layout[key[0]]+=delta
 if key[2]=='strong':strong+=delta
assert len(allids)==4745 and len(pairs)==24 and sum(layout.values())==3 and strong==4
facts=dict(layouts=sum(v>0 for v in layout.values()),net_extra_clean_active=sum(layout.values()),own_reflection_injury=obs['guide']['reflection']+obs['control']['reflection'],positive_clean_fire_rows=obs['guide']['positive'],positive_games=obs['guide']['positive_games'],strict_preinjury_hits=obs['guide']['strict'],strong_extra_clean_active=strong);assert facts==N['facts']
checks={k:(facts[k]==0 if k=='own_reflection_injury' else facts[k]>=R['gate_thresholds_fixed'][k]) for k in facts};assert checks==N['checks']==R['facts']['final_teacher_checks'] and [k for k,b in checks.items() if not b]==['net_extra_clean_active']
assert C['complete'] and C['status']=='FAIL' and not C['pending'] and R['facts']['status']=='FAIL' and not R['writer_executed'] and R['optimizer_steps']==0 and not R['uncompleted_keys'] and not R['pending']
assert N['release']=='BLOCKED' and N['status']=='FAIL' and not N['writer_authorized'] and not N['optimizer_authorized'] and not N['auto_deploy'] and N['open']==[{'acceptance':'Explain actual failed criterion using verified course records and independent attribution. No threshold changes, blind fitting or strategy modification.','id':'R203_DIAGNOSE_NET_EXTRA_CLEAN_ACTIVE','observed':3,'operator':'>=','required':4}]
assert N['artifacts']['aggregate_source']==sha(W/'r203-final-teacher-aggregate/aggregate.py') and N['artifacts']['chain_source']==sha(W/'r203-approval-chain-independent/check.py') and N['artifacts']['adapter']==sha(W/'r203-post-course-next/next.py')
out=dict(pins=dict(zip(paths,expected)),stages=stages,unique_rows=len(allids),pairs=len(pairs),by_mode={k:dict(v) for k,v in obs.items()},layout=dict(layout),cofactor_wins_excluded=excluded,checks=checks,facts=facts,status='FAIL',writer_authorized=False,optimizer_authorized=False,release='BLOCKED',scope='Independent read-only reaggregation of existing real archive/NPZ and anchored independent physics reports; not a fresh all-physics rerun, not external institution or Baby.')
(D/'report.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:out[k] for k in ('unique_rows','by_mode','layout','cofactor_wins_excluded','checks','status','release')},indent=2))
