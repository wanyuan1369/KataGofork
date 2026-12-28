"""Evidence-only automatic continuation for the two-player off-policy dataset.
Validates the applied transformation separately from raw joint edges and actual
continuous behavior. Never runs commands from a manifest or awards a win.
"""
import json,math,re,zipfile
from pathlib import Path
from katatank.duel_course_targets import arr
from katatank.duel_course_review import H,read,need,inside
SCHEMA='katatank-own-processed-policy-v1'
def readrow(x,i,w=37):return x[i*w:(i+1)*w]
def reconstruct(raw,w,u,p,legal,scale):
 n=len(raw);need(0<n==len(w)==len(u)==len(p)==len(legal),'incompatible columns')
 need(all(type(v) is int and v>=0 for v in raw) and math.isfinite(scale) and scale>=0,'invalid raw visits or scale')
 need(all(math.isfinite(a) for col in (w,u,p) for a in col) and all(x>=0 for x in w+p) and abs(sum(p)-1)<1e-6,'invalid backing/priors')
 need(all(abs(v)<=1.000001 for v in u) and all(not(v or z or x or y) or ok for v,z,x,y,ok in zip(raw,w,u,p,legal)),'outside legal mask')
 js=[j for j in range(n) if raw[j]]
 need(js and all((w[j]>0 and p[j]>0) if raw[j] else (w[j]==0 and u[j]==0) for j in range(n)),'unvisited stats or visited prior')
 best=max(js,key=lambda j:w[j]*(raw[j]-1)/raw[j]+2*p[j]);bestscore=u[best]+p[best]*scale/(1+w[best])
 use=w.copy()
 for j in js:
  if j==best:continue
  gap=bestscore-u[j];use[j]=math.ceil(w[j] if gap<=0 else min(w[j],max(0,p[j]*scale/gap-1)))
 top=max(use);cut=min(1,top/64);use=[v if v>=cut else 0 for v in use]
 mult=10/top if top<10 else 30000/top if top>30000 else 1
 q=[math.floor(x*mult+.5) for x in use];return q,[x/sum(q) for x in q]
def decode_archive(p,tape,rep,plan):
 names={'tick':'<i8','seat':'<i8','search_visits':'<i4','search_q_wl':'<f4','legal':'|b1','target_weights':'<f8','target_utilities':'<f8','target_priors':'<f8','target_scales':'<f8','target_int16':'<i2','target_normalized':'<f8','root_joint_offsets':'<i8','root_joint_actions':'<i2','root_joint_counts':'<i4','terminal_points':'<f4'}
 text=tape.read_bytes();act=json.loads(text);need(H(text)==plan['tape_sha'],'source action tape identity')
 with zipfile.ZipFile(p) as z:
  need(not {'chosen.npy','rng.npy','sample_seed.npy'}&set(z.namelist()),'invented behavior sampling provenance')
  d={k:arr(z,k,t) for k,t in names.items()}
  def string(name,expected):
   import io,ast,struct
   b=z.read(name+'.npy');need(b[:8]==b'\x93NUMPY\x01\x00','bad string array');n=struct.unpack('<H',b[8:10])[0];h=ast.literal_eval(b[10:10+n].decode('ascii'));need(h==dict(descr='<U'+str(len(expected)),shape=(),fortran_order=False) and b[10+n:]==expected.encode('utf-32le'),'mismatched string binding: '+name)
  for k,v in [('schema','katatank-reanalysis-policy-target-v2'),('source','own_teacher_native_reanalysis'),('target_profile','independent-seat-no-lcb-v1'),('terminal_state_sha256',plan['terminal_sha']),('behavior_tape_json',text.decode()),('behavior_sha256',plan['tape_sha'])]:string(k,v)
 rows=rep['rows'];m=len(act);need(m==rep['decision_count'] and rows==2*m and rep['maxTick']>rep['terminal_tick']>act[-1][0] and d['terminal_points'][1]==rep['terminal_points'],'terminal or expected two-seat shape')
 for k in ('legal','search_visits','search_q_wl','target_weights','target_utilities','target_priors','target_int16','target_normalized'):need(d[k][0]==(rows,37),'matrix: '+k)
 for k in ('seat','tick','target_scales'):need(d[k][0]==(rows,),'row vector')
 ds={k:v[1] for k,v in d.items()};o=ds['root_joint_offsets'];ja=ds['root_joint_actions'];cnt=ds['root_joint_counts']
 need(len(o)==m+1 and o[0]==0 and o[-1]==len(cnt)==len(ja)//2 and d['root_joint_actions'][0]==(len(cnt),2),'joint shape')
 changed=fire=rawfire=0
 for i,(tick,acts) in enumerate(act):
  need(len(acts)==2 and o[i]<o[i+1] and all(type(a) is dict for a in acts),'behavior or offsets')
  mm=[[0]*37 for _ in (0,1)];seen=set()
  for k in range(o[i],o[i+1]):
   a=tuple(ja[k*2:k*2+2]);need(a not in seen and cnt[k]>0 and all(0<=v<37 for v in a),'bad represented joint');seen.add(a)
   for s in (0,1):mm[s][a[s]]+=cnt[k]
  for s in (0,1):
   j=2*i+s;raw=mm[s];need(ds['tick'][j]==tick and ds['seat'][j]==s and raw==readrow(ds['search_visits'],j) and sum(raw)>0,'joint-edge marginal/tick/seat')
   need(all(math.isfinite(x) and abs(x)<=1 and (v>0 or x==0) for x,v in zip(readrow(ds['search_q_wl'],j),raw)),'Q must remain attached to actual visited edges')
   q,norm=reconstruct(raw,*[readrow(ds[k],j) for k in ('target_weights','target_utilities','target_priors','legal')],ds['target_scales'][j]);need(q==readrow(ds['target_int16'],j) and norm==readrow(ds['target_normalized'],j),'transformed label does not match root')
   changed+=any(abs(v/sum(raw)-x)>1e-9 for x,v in zip(norm,raw));fire+=sum(norm[8::2]);rawfire+=sum(raw[8::2])/sum(raw)
 need(rep['changed_rows']==changed and rep['npz_sha']==H(p.read_bytes()),'reported label changes or archive hash')
 return dict(rows=rows,roots=m,changed_rows=changed,raw_fire_mass_sum=rawfire,processed_fire_mass_sum=fire)
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch('[A-Za-z0-9-]{1,50}',m['id']),'wrong observation scope')
 paths={}
 for k,z in m['artifacts'].items():
  p=inside(root,z['file']);need(H(p.read_bytes())==z['sha256'],'changed artifact '+k);paths[k]=p
 rp=read(paths['report']);plan=read(paths['plan']);need(rp['plan']==plan and plan['source']['dirty'] is False and len(plan['courses'])>=2,'missing clean provenance/two courses')
 rs={r['course']:r for r in rp['records']};need(len(rs)==len(rp['records'])==len(plan['courses'])==len({r['map'] for r in plan['courses']}),'duplicate or missing training geography')
 sf=[decode_archive(paths['npz-'+c['name']],paths['tape-'+c['name']],rs[c['name']],c) for c in plan['courses']]
 a,b=[rp['runs'][k] for k in ('raw','processed')]
 need(a['initial_model']==b['initial_model'] and a['final_model']!=b['final_model'] and all(z['initial_model']!=z['final_model'] for z in (a,b)),'no true matched parameter updates')
 need(all(H(paths['weights-'+k].read_bytes())==rp['runs'][k]['weight_sha'] for k in ('raw','processed')),'saved checkpoint identity')
 def sequence(x):
  steps=x['steps'];total=0
  for st in steps:
   ix=st['rows'];total+=len(ix);need(ix and 0<=min(ix)<=max(ix)<rs[st['course']]['rows'] and math.isfinite(st['gradient_l2']) and st['gradient_l2']>0 and st['metrics']['samples']==total,'not an actual recorded update')
  need(total>0,'no consumed samples');return [(s['course'],s['rows']) for s in steps],total
 sa,na=sequence(a);sb,nb=sequence(b);need(sa==sb and na==nb,'mismatched sampled batches')
 facts=dict(courses=len(sf),full_teacher_roots=sum(x['roots'] for x in sf),both_seat_rows=sum(x['rows'] for x in sf),changed_rows=sum(x['changed_rows'] for x in sf),actual_updates_each=len(sa),consumed_each=na,weights_sha256={k:rp['runs'][k]['weight_sha'] for k in ('raw','processed')},raw_or_processed_native_wins=None)
 return dict(schema='katatank-offpolicy-projection-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),scope='own-teacher original-C full trajectories: off-policy learner update; no new wins or formal qualification',facts=facts,open=[dict(id='MATCHED_PROJECTION_EVAL',diagnosis='The stored policy target and independent raw target generated different learners; training is not a match.',acceptance='Compare both unchanged models in the same complete, registered ordinary native matches; preserve invalids, traces, and no-fallback enforcement. No promotion based on offline loss.'),dict(id='ACTIVE_ORIGINAL_METHOD',diagnosis='Off-policy processed no-LCB profile is proven in this dataset. Raw visits/behavior still differ by design from original Go.',acceptance='Isolate each optional root prior/LCB/behavior choice, quantify both-seat results, and retain the unsupported Go-specific features, auxiliaries, and original distributed training as explicit gaps.')],new_games_from_reanalysis=0,may_promote=False)
