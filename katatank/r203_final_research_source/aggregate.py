"""Frozen R203 teacher gate only; no game, writer, optimizer, or map loading."""
from pathlib import Path
import argparse,collections,gzip,hashlib,io,json,math,zipfile,sys
import numpy as np
W=Path(__file__).resolve().parents[1];P=W/'r203-course-batched';A=P/'archives'
sys.path[:0]=[str(W/'R160-code'),str(W/'R160-code/python')]
from katatank.nn_features import ACTIONS
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS]);assert len(FIRE)==97 and FIRE.sum()==45
PINS={'registration.json':'462be8876a74fd2d9386d8e86b2951080ffa4ba2dc2aea10d649c506463d5ba8','authorization-g0.json':'96cf55527992ac29f714d3e4c2992b9d415ed6983ac85053a7c587c340605607','gate.json':'877c4d16aa002d813fe844523bd3e5dc50e09cd49e62e2fa2dc93acef1e7aba2','gate-detail.json':'9ba008aaf1c0f0100fdb5d2f2497062e4d797ca0b3c00a75855be000b20ed32b'}
RECOVERY='4f71f607530b3c555f57618f277c14a860a985d579406230d1b1bad729de501e'
OLD_REPORTS={0:'e6179a1394608092a5baed3ee93507d5376863fcdf81ac3f2a9ba7e2416f4c05',1:'a79cf82a258d0039bb7ec066060479daf4e0a7e3cf57627bc02e691468b8b9eb',2:'4da45dac1335d2ec95b58a42fe5be0c2b0ed8473e5928199879e8a0249283b42'}
EXPECTED_GATE=dict(net_extra_clean_active=4,layouts=3,strong_extra_clean_active=1,positive_clean_fire_rows=32,positive_games=4,strict_preinjury_hits=8,own_reflection_injury=0,selected_unique_clean_fire_rows=16,selected_games=4,selected_strong_rows=4,selected_true_hit_roots=4)
PRODUCER='ed65b77aded024f3043561c94adde9e8d24b18a0845c826494b17cb74130a904'
def need(x,msg):
 if not x:raise ValueError(msg)
def H(b):return hashlib.sha256(b).hexdigest()
def sha(p):return H(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def unique_records(xs,key):
 d={x[key]:x for x in xs};need(len(d)==len(xs),'duplicate fixed key');return d
def check_sha(actual,wanted,msg):need(actual==wanted,msg+' SHA mismatch')
def clean_formula(score,hero_alive,enemy_alive,direct,enemy_self,enemy_storm,hero_self):
 return score==100 and hero_alive and not enemy_alive and direct and enemy_self==0 and enemy_storm==0 and hero_self==0
def summarize(rows,complete):
 keys=[x['key'] for x in rows];need(len(keys)==len(set(keys)),'duplicate roster outcome')
 per={m:collections.Counter() for m in ('guide','control')};pairs={};allrows=set()
 for x in rows:
  m=x['mode'];need(m in per,'bad mode')
  ids=set(x['row_ids']);need(len(ids)==len(x['row_ids']) and not allrows&ids,'cross-game duplicate row ID');allrows|=ids
  need(x['clean_active']==clean_formula(x['score'],x['hero_alive'],x['enemy_alive'],x['direct_final'],x['enemy_selfhits'],x['enemy_storm'],x['hero_selfhits']),'false clean-active')
  p=per[m];p.update(games=1,wins=x['score']==100,draws=x['score']==50,losses=x['score']==0,clean_active=x['clean_active'],strong_clean_active=x['clean_active'] and x['opponent']=='strong',owned_rows=len(ids),own_shots=x['shots'],own_hits=x['hits'],own_reflection_injury=x['reflection'],strict_preinjury_hit_roots=len(set(x['strict_hit_ids'])),positive_clean_fire_rows=len(set(x['positive_fire_ids'])) if x['clean_active'] else 0,positive_clean_games=bool(x['positive_fire_ids']) and x['clean_active'],search_over100=x['search_over100'],response_over100=x['response_over100'])
  pair=(x['layout'],x['hero'],x['opponent'],x['seed'],x['map_sha']);s=pairs.setdefault(pair,{})
  need(m not in s,'duplicate paired arm');s[m]=x['clean_active']
 net=0;strong=0;by=collections.Counter()
 for k,v in pairs.items():
  need(set(v)=={'guide','control'},'missing matched arm inside completed stage')
  delta=int(v['guide'])-int(v['control']);net+=delta;by[k[0]]+=delta
  if k[2]=='strong':strong+=delta
 g=per['guide'];reflection=per['guide']['own_reflection_injury']+per['control']['own_reflection_injury']
 checks=dict(net_extra_clean_active=net>=4,layouts=sum(v>0 for v in by.values())>=3,strong_extra_clean_active=strong>=1,positive_clean_fire_rows=g['positive_clean_fire_rows']>=32,positive_games=g['positive_clean_games']>=4,strict_preinjury_hits=g['strict_preinjury_hit_roots']>=8,own_reflection_injury=reflection==0)
 if complete:need(len(rows)==48 and len(pairs)==24 and set(by)==set(range(6)),'full 48 exact paired')
 return dict(status=('PASS' if all(checks.values()) else 'FAIL') if complete else 'INCOMPLETE',final_teacher_checks=checks if complete else None,partial_threshold_indicators=checks if not complete else None,net_clean=net,strong_net=strong,net_by_layout=dict(by),positive_layout_count=sum(v>0 for v in by.values()),all_own_reflection_injury=reflection,owned_rows_unique=len(allrows),by_mode={k:dict(v) for k,v in per.items()},completed_pairs=len(pairs),complete=complete,writer_executed=False,optimizer_steps=0)
def archived_root(z,folder,rec):
 path=folder+'/'+rec['json'];blob=z.read(path);raw=gzip.decompress(blob);proof=json.loads(z.read(path+'.sha256.json'))
 expected=dict(codec='gzip',raw_sha=H(raw),compressed_sha=H(blob),raw_bytes=len(raw),compressed_bytes=len(blob))
 need(proof==expected==rec['trace_transport'],'actual gzip transport')
 check_sha(H(blob),rec['json_sha'],'actual root json')
 return json.loads(raw)
def game(z,key,entry,f,manifest_files):
 name=key['key'];hero=key['hero'];enemy=1-hero;folder='g0/'+name
 rb=z.read(folder+'/receipt.json');r=json.loads(rb);need(H(rb)==entry['receipt_sha']==f['receipt_sha']==manifest_files[folder+'/receipt.json']['sha'],'actual receipt identity')
 need(r['key']==key==f['key'] and r['terminal'] is True and f['natural_terminal'] is True and f['independent_original_c_replay'] is True and r['producer']['model_fp']==PRODUCER and r['producer']['producer_kind']=='swa' and r['terminal_sha']==f['terminal_sha'] and r['terminal_tick']==entry['terminal_tick']==f['frames'] and r['points']==entry['points']==f['points'],'actual reviewed natural and source')
 lb=z.read(folder+'/learner.npz');need(H(lb)==r['learner_sha']==manifest_files[folder+'/learner.npz']['sha'],'actual learner SHA')
 with np.load(io.BytesIO(lb),allow_pickle=False) as d:
  n=len(d['row_id']);ids=d['row_id'].tolist();tick=d['tick'];seat=d['seat'];legal=d['legal'];vis=d['search_visits'];tar=d['target_int16'];chosen=d['chosen'];pts=d['row_terminal_points']
  need(n==r['roots']==r['rows']==entry['roots']==f['roots']==len(r['root_files']) and r['row_ids']==ids and len(set(ids))==n and np.array_equal(tick,np.arange(n)*4) and np.all(seat==hero) and np.all(pts==r['points'][hero]),'owned row identity and terminal')
  need(legal.shape==vis.shape==tar.shape==(n,97) and legal.dtype==bool and np.all(vis>=0) and not np.any(vis[~legal]) and not np.any(tar[~legal]) and not np.any(tar[vis==0]) and np.all(legal[np.arange(n),chosen]),'real legal visits and processed-positive support')
  positive=sorted(set(np.asarray(ids)[np.any(legal[:,FIRE]&(vis[:,FIRE]>0)&(tar[:,FIRE]>0),axis=1)].tolist()))
  legal_n=int(legal[:,FIRE].any(1).sum());fire_n=int((vis[:,FIRE].sum(1)>0).sum());fire_vis=int(vis[:,FIRE].sum())
 need(legal_n==f['legal_fire_windows'] and fire_n==f['fire_visit_rows'] and fire_vis==f['fire_visits'],'independent fire counts')
 # Reaggregate actual event/clock/root identity from raw trace, not independent stats.
 traces=[];events=[];first=None;shots=[0,0];search=resp=0
 for j,rec in enumerate(r['root_files']):
  t=archived_root(z,folder,rec);need(t['tick']==j*4 and t['real_seats']==[hero] and t['producer']==r['producer'] and t['chosen_ids'][hero]==int(chosen[j]),'actual trace owned root')
  ident=dict(scope='R203-course-row-v1',generation=key['generation'],game=name,map=key['map_sha'],seed=key['seed'],seat=hero,tick=t['tick'],producer=r['producer'],root=t['before_sha'])
  need(H(canonical(ident))==ids[j],'canonical real row ID')
  if j:need(traces[-1]['after_sha']==t['before_sha'],'actual tape continuity')
  if first is None and t['tick']>=60 and (any(e['victim']==hero for e in t['events']) or t['storm_after'][hero]>t['storm_before'][hero] or t['hp_after'][hero]<t['hp_before'][hero]):first=t['tick']
  events+=t['events'];shots=[shots[s]+t['emitted'][s] for s in (0,1)];search+=t['search_ms']>100;resp+=t['response_ms']>100;traces.append(t)
 need(traces[-1]['after_sha']==r['terminal_sha'] and events==r['events'] and shots==r['shots']==f['shots'] and search==r['search_over100']==f['search_over100'] and resp==r['response_over100']==f['response_over100'] and first==f['first_own_injury_root_tick'],'actual natural events/clock/first injury')
 last=traces[-1];hits=[sum(e['owner']==s and e['victim']!=s for e in events) for s in (0,1)];selfhits=[sum(e['owner']==e['victim']==s for e in events) for s in (0,1)]
 reflected=sum(e['owner']==e['victim']==hero and e['bounces_before_damage']>0 for e in events)
 ha=last['hp_after'][hero]>0;ea=last['hp_after'][enemy]>0;direct=any(e['owner']==hero and e['victim']==enemy and e['tick']==r['terminal_tick']-1 and e['bounces_before_damage']==0 for e in events)
 enemy_storm=last['storm_after'][enemy];score=r['points'][hero];clean=clean_formula(score,ha,ea,direct,selfhits[enemy],enemy_storm,selfhits[hero])
 need(hits==r['hits']==f['hits'] and selfhits==r['selfhits']==f['selfhits'] and reflected==f['hero_reflection_injury_count'] and ha==f['hero_alive'] and ea==f['enemy_alive'] and direct==f['decisive_own_direct_projectile'] and selfhits[enemy]==f['enemy_self_projectile_hits'] and enemy_storm==f['enemy_storm_hits'] and clean==f['clean_active'] and last['hp_after'][hero]==f['hero_hp'] and last['hp_after'][enemy]==f['enemy_hp'],'recomputed clean active/own reflection/final direct, actual not declared win')
 own={}
 for e in events:
  if e['owner']==hero and e['victim']==enemy:own.setdefault(e['projectile_id'],e)
 known=set();strict=set();hitroots=set()
 for x in f['first_attributed_enemy_hit_by_own_projectile']:
  pid=x['projectile_id'];bt=x['birth_root_tick'];ht=x['hit_root_tick'];j=bt//4;hj=ht//4;need(pid not in known and pid in own and x['owner']==hero and x['victim']==enemy and x['actual_emitted'] is True and x['actual_first_enemy_hp_hit'] is True,'actual attributed projectile identity')
  need(0<=j<n and 0<=hj<n and bt==j*4 and ht==hj*4 and bt<=x['birth_tick']<bt+4 and ht<=x['hit_tick']<ht+4 and x['birth_tick']<=x['hit_tick']==own[pid]['tick'] and x['birth_row_id']==ids[j] and traces[j]['emitted'][hero]>0 and bool(FIRE[chosen[j]]) and own[pid] in traces[hj]['events'],'actual attributed born-and-hit root')
  known.add(pid);hitroots.add(ids[j])
  if first is None or (bt<first and ht<first):strict.add(ids[j])
 need(known==set(own),'all actual own-hit projectile IDs')
 if 'strict_preinjury_hit_roots' in f:need(len(strict)==f['strict_preinjury_hit_roots'],'actual strict earlier root count')
 if 'positive_fire_target_rows' in f:need(len(positive)==f['positive_fire_target_rows'],'actual positive fire targets')
 return dict(key=name,layout=key['index'],hero=hero,opponent=key['opponent'],mode=key['mode'],seed=key['seed'],map_sha=key['map_sha'],receipt_sha=H(rb),learner_sha=H(lb),row_ids=ids,positive_fire_ids=positive,actual_hit_ids=sorted(hitroots),strict_hit_ids=sorted(strict),score=score,clean_active=clean,hero_alive=ha,enemy_alive=ea,direct_final=direct,enemy_selfhits=selfhits[enemy],enemy_storm=enemy_storm,hero_selfhits=selfhits[hero],reflection=reflected,first_own_injury_root_tick=first,shots=shots[hero],hits=hits[hero],search_over100=search,response_over100=resp,strict_deployment_valid=False)
def validate_stage(i,reg,keys,previous):
 roster=reg['stages'][i];d=W/f'r203-stage{i}-independent';mp=A/f'stage-{i}-manifest.json';vp=A/f'stage-{i}-verified.json';zp=A/f'stage-{i}.zip';ip=d/'report.json';ap=d/'archive-proof.json'
 needed=[mp,vp,zp,ip,ap]
 if not all(p.is_file() for p in needed):return None,dict(stage=i,missing=[str(p.relative_to(W)) for p in needed if not p.is_file()])
 m=read(mp);v=read(vp);r=read(ip);proof=read(ap)
 if i in OLD_REPORTS:check_sha(sha(ip),OLD_REPORTS[i],'frozen historical independent report')
 need(m['complete'] is True and m['stage']==v['stage']==r['stage']==i and v['complete'] is True and v['library_verified'] is True and v['local_and_retrieved_member_sha_and_crc'] is True and r['independent_pass'] is True and r['registered_stage_keys']==roster['keys'] and m['roster']==v['roster']==roster,'actual fixed complete stage and independent audit')
 for item in (m,v,r):need(item['registration_sha']==PINS['registration.json'] and item['authorization_sha']==PINS['authorization-g0.json'],'fixed stage source/auth')
 need(v['manifest_sha']==r['manifest_sha']==proof['manifest_sha']==sha(mp) and r['archive_receipt_sha']==proof['verified_receipt_sha']==sha(vp) and r['archive_proof_sha']==sha(ap),'actual independent linked stage archive')
 retrieve=P/v['download_path'];need(retrieve.resolve().is_relative_to(A.resolve()) and retrieve.is_file(),'actual retrieved ZIP absent')
 zipsha=sha(zp);need(zipsha==sha(retrieve)==v['zip_sha']==v['library_download_sha']==proof['zip_sha']==proof['retrieved_sha'] and proof['library_id']==v['library_id'] and proof['all_member_bytes_hash_crc_exact'] is True,'actual local+Library returned archive bytes')
 approval=P/f'approval-stage-{i}.json'
 if i==0:
  approval=W/'r203-stage0-approval-recovery/stage0_approval.json'
  check_sha(sha(approval),'e870a78133fe544beaf33512ef420318c34ddf49b00a0697de74a3a1a9daffc8','original stage0 approval')
 if i>=2:
  need(sha(W/'r203-runtime-recovery-independent/report.json')==RECOVERY and r['recovery_audit_sha']==RECOVERY and approval.is_file(),'restored runtime independent gate / stage approval')
  a=read(approval);need(a['approved'] is True and a['stage']==i and a['registration_sha']==PINS['registration.json'] and a['authorization_sha']==PINS['authorization-g0.json'] and a['roster']==roster and a['previous_archive_receipt_sha']==previous['verified_sha'] and a['previous_manifest_sha']==previous['manifest_sha'] and a['previous_independent_report_sha']==previous['report_sha'] and a['runtime_recovery_independent_sha']==RECOVERY,'immutable preceding stage chain')
 mf=unique_records(m['files'],'path');entries=unique_records(m['games'],'key')
 need(list(entries)==roster['keys'] and set(r['files'])==set(entries) and len(r['games'])==8,'all eight fixed actual natural entries')
 rows=[]
 with zipfile.ZipFile(zp) as z, zipfile.ZipFile(retrieve) as rz:
  need(z.testzip() is None and rz.testzip() is None and z.namelist()==rz.namelist() and set(z.namelist())==set(mf)|{'batch-manifest.json'} and len(z.namelist())==len(mf)+1==proof['member_count'] and len(mf)==v['file_count'],'actual zip CRC/member roster')
  need(z.read('batch-manifest.json')==mp.read_bytes()==rz.read('batch-manifest.json'),'actual manifest bytes')
  for n,f in mf.items():
   b=z.read(n);need(H(b)==f['sha'] and len(b)==f['bytes'] and rz.read(n)==b,'actual each zip member '+n)
  for k in roster['keys']:
   fp=d/(k+'.json');check_sha(sha(fp),r['files'][k],'independent actual game review');f=read(fp);merged=next(x for x in r['games'] if x['key']['key']==k);need(all(merged.get(x)==y for x,y in f.items()),'independent stage report preserves true game facts')
   rows.append(game(z,keys[k],entries[k],f,mf))
 need(sum(len(x['row_ids']) for x in rows)==r['roots']==r['unique_owned_rows']==v['verified_raw_root_count'],'independent stage natural denominator')
 meta=dict(stage=i,manifest_sha=sha(mp),verified_sha=sha(vp),report_sha=sha(ip),archive_proof_sha=sha(ap),archive_sha=zipsha,retrieved_sha=sha(retrieve),library_id=v['library_id'],approval_sha=sha(approval) if approval.is_file() else None,recovery_gate=RECOVERY if i>=2 else None,keys=roster['keys'])
 return rows,meta
def negative_fixture():
 # Synthetic arithmetic-only threshold fixtures; never actual games.
 reg=read(P/'registration.json');rows=[]
 for k in reg['keys']:
  win=k['mode']=='guide' and (k['index'],k['hero'],k['opponent']) in [(0,0,'old'),(1,0,'old'),(2,0,'strong'),(3,0,'old')]
  ids=[f"synthetic:{k['key']}:{j}" for j in range(8)]
  rows.append(dict(key=k['key'],layout=k['index'],hero=k['hero'],opponent=k['opponent'],mode=k['mode'],seed=k['seed'],map_sha=k['map_sha'],row_ids=ids,positive_fire_ids=ids if win else [],strict_hit_ids=ids[:2] if win else [],score=100 if win else 0,clean_active=win,hero_alive=win,enemy_alive=not win,direct_final=win,enemy_selfhits=0,enemy_storm=0,hero_selfhits=0,reflection=0,shots=2 if win else 0,hits=2 if win else 0,search_over100=1,response_over100=0))
 need(summarize(rows,True)['status']=='PASS','synthetic exact threshold positive')
 import copy
 neg=[]
 def rejected(name,fn):
  try:fn()
  except ValueError:neg.append(name)
  else:raise AssertionError('negative passed '+name)
 need(summarize(rows[:24],False)['status']=='INCOMPLETE','partial must not final verdict');neg.append('partial stage remains INCOMPLETE')
 rejected('missing stage falsely labeled complete',lambda:summarize(rows[:40],True))
 rejected('duplicate fixed key',lambda:summarize(rows+[rows[0]],True))
 rejected('changed actual SHA',lambda:check_sha('a','b','negative'))
 a=copy.deepcopy(rows);a[0]['clean_active']=True;rejected('false declared clean-active',lambda:summarize(a,True))
 a=copy.deepcopy(rows);a[0]['reflection']=1;need(summarize(a,True)['status']=='FAIL','reflection on control must fail');neg.append('control self-reflection detected')
 a=copy.deepcopy(rows);a[1]['positive_fire_ids']=[];a[0]['positive_fire_ids']=['synthetic-control-unused']*100;need(summarize(a,True)['status']=='FAIL','control cannot rescue guide fire');neg.append('guide-only threshold')
 a=copy.deepcopy(rows);a[1]['strict_hit_ids']=[];need(summarize(a,True)['status']=='FAIL','strict actual hit threshold');neg.append('strict hit threshold')
 return neg
def run(out):
 need(all(sha(P/p)==v for p,v in PINS.items()),'frozen registration/auth/gates');reg=read(P/'registration.json')
 need(read(P/'gate.json')==EXPECTED_GATE and len(reg['keys'])==48 and len(reg['stages'])==6,'predeclared thresholds exact')
 keys=unique_records(reg['keys'],'key');need(list(keys)==[k for stage in reg['stages'] for k in stage['keys']],'all 48 fixed')
 rows=[];stages=[];pending=[];blocked=False
 for i in range(6):
  if blocked:pending.append(dict(stage=i,reason='previous stage unverified or incomplete'));continue
  try:
   q,meta=validate_stage(i,reg,keys,stages[-1] if stages else None)
   if q is None:pending.append(meta);blocked=True
   else:rows+=q;stages.append(meta);print('verified stage',i,'total',len(rows),flush=True)
  except (ValueError,KeyError,FileNotFoundError,zipfile.BadZipFile,AssertionError) as e:pending.append(dict(stage=i,error=str(e),state='EVIDENCE_FAILURE_NO_FINAL_VERDICT'));blocked=True
 complete=len(stages)==6 and len(rows)==48
 sums=summarize(rows,complete);outdata=dict(schema='R203-automatic-teacher-aggregate-v1',source_sha=sha(Path(__file__).resolve()),pins=PINS,recovery_gate_sha=RECOVERY,gate_thresholds_fixed=EXPECTED_GATE,completed_stages=stages,actual_verified_games=len(rows),fixed_total_games=48,pending=pending,uncompleted_keys=[k for k in keys if k not in {x['key'] for x in rows}],facts=sums,rows=rows,negative_fixtures=negative_fixture(),writer_executed=False,optimizer_steps=0,scope='True natural training teachers only; no held geometry, no deployment claim. Full gate only after all48 and all six independent verified archive proofs.')
 Path(out).write_text(json.dumps(outdata,indent=2,sort_keys=True)+'\n')
 print(sums['status'],len(rows),'of48',sums['net_clean'],sums['by_mode'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();run(a.out)
