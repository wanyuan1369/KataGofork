"""Verify course-pinned original-style joint search, updated student, and a
separate ordinary matchup. Count unique joint visits and per-seat edges separately."""
import collections,json,math,re
from pathlib import Path
from katatank.duel_course_review import inside,read,need,H
from katatank.duel_ray_receipt import numeric
from katatank.duel_bridge_receipt import is_fire
from katatank.duel_generation_comparison import compare
SCHEMA='katatank-course-fork-two-seat-pvt-v1'
def totals(v):
 w=sum(v);need(w>0 and min(v)>=0,'invalid weights');return tuple(x/w for x in v)
def segment(reg,j,f,report,attr):
 root=f.parent;k=read(f);q=j['game'];ind=j['index'];start=q['fork_start'];en=k['end_tick'];n=k['roots'];m=k['rows'];c=read(root/'funnel.json');p=root/'verified.npz'
 need(reg['source']==k['source'] and reg['base_fingerprint']==report['before']['raw'] and k==report['inputs'][ind] and k['data_sha']==H(p.read_bytes()) and k['funnel_sha']==H((root/'funnel.json').read_bytes())==attr['funnel_sha'],'wrong learner or trace')
 need(k['original_trace']==k['repeat_trace']==H((root/'original/trace.json').read_bytes())==H((root/'repeat/trace.json').read_bytes()) and k['original_npz']==k['repeat_npz']==H((root/'original/learner-view.npz').read_bytes())==H((root/'repeat/learner-view.npz').read_bytes()),'full recollection differed')
 pre=(root/'prefix.json').read_bytes();native=(root/'root-native.bin').read_bytes();need(H(pre)==j['prefix_sha'] and len(json.loads(pre))==j['prefix_count'] and H(native)==j['root_native_sha'] and H(native+bytes(j['root_changes']))==j['root_state_sha']==attr['root_state_sha'],'foreign prefix')
 need(n==(en-start+3)//4 and start>0 and en<=k['maxTick']==7200 and m==2*n and len(c)==n and q['budget']==8 and q['depth']==2 and q['noise'] is True,'bad root counts')
 def arr(key,sh,dt,fmt):return numeric(p,key,sh,dt,fmt)
 off=arr('root_joint_offsets',(n+1,),'<i8','q');pairs=arr('root_joint_actions',(off[-1],2),'<i2','h');counts=arr('root_joint_counts',(off[-1],),'<i4','i');raw=arr('search_visits',(m,37),'<i4','i');norm=arr('target_normalized',(m,37),'<f8','d');quant=arr('target_int16',(m,37),'<i2','h');legal=arr('legal',(m,37),'|b1','?');replay=arr('joint_replay',(n,2),'<i2','h');fire=sum(sum(v[t] for t in range(37) if is_fire(t)) for v in raw);multi=sum(sum(x>0 for x in v)>1 for v in raw);changed=0
 need(off[0]==0 and all(a<b for a,b in zip(off,off[1:])) and min(counts)>0,'joint offsets')
 for i,z in enumerate(c):
  rr=[collections.Counter(),collections.Counter()];a,b=off[i:i+2];need(len(set(pairs[a:b]))==b-a and sum(counts[a:b])==q['budget'],'joint coverage')
  for (u,v),ct in zip(pairs[a:b],counts[a:b]):rr[0][u]+=ct;rr[1][v]+=ct
  need(replay[i]==tuple(z['chosen']) and z['tick']==start+i*4,'behavior lineage')
  for s in (0,1):
   t=2*i+s;vr=raw[t];qr=quant[t];pr=norm[t];want=totals(qr)
   need(tuple(rr[s][a] for a in range(37))==vr and all(x==0 or legal[t][a] for a,x in enumerate(vr)) and legal[t][replay[i][s]] and all(x==0 or legal[t][a] for a,x in enumerate(qr)),'joint marginal or mask')
   need(max(abs(x-y) for x,y in zip(want,pr))<1e-12,'quantized target normalization');changed+=max(abs(x-y) for x,y in zip(totals(vr),pr))>1e-8
 need(fire==k['fire_visits'] and changed==k['changed_policy_rows'] and multi==k['multiaction_rows'] and sum(counts)*2==k['total_visits'],'inconsistent learner aggregates')
 ev=[e for z in c for e in z['events']];prior=[e for e in ev if e['projectile_id']<attr['root_next_id']];new=[e for e in ev if e['projectile_id']>=attr['root_next_id']];need(prior==attr['inherited_events'] and new==attr['fresh_events'],'wrong inherited events')
 return dict(index=ind,root_tick=start,terminal_tick=en,points=k['points'],joint_roots=n,joint_trajectories=sum(counts),seat_rows=m,seat_edge_visits=k['total_visits'],processed_diff=changed,multiaction=multi,fire_visits=fire,emitted=sum(a['emitted'] for a in k['firestats']),fresh_hits=sum(e['owner']!=e['victim'] for e in new),fresh_self_hits=sum(e['owner']==e['victim'] for e in new),inherited_hits=len(prior))
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch('[A-Za-z0-9-]{1,50}',m['id']),'basis');ff={}
 for n,v in m['artifacts'].items():
  f=inside(root,v['file']);need(H(f.read_bytes())==v['sha256'],'changed '+n);ff[n]=f
 reg=read(ff['reg']);rep=read(ff['training']);orig=read(ff['original_course']);at=read(ff['attribution']);need(reg['source']==rep['source'] and not reg['source']['dirty'] and H(ff['reg'].read_bytes())==rep['registration_sha']==at['registration_sha'] and H(ff['original_course'].read_bytes())==reg['course_registration_sha'],'base')
 need(len(reg['jobs'])==2 and len({j['source_map'] for j in reg['jobs']})==2 and all(j['source_map'] in orig['train'] and j['source_map'] not in orig['holdout'] for j in reg['jobs']),'holdout contamination')
 forks=[segment(reg,j,ff['fork'+str(i)],rep,at['forks'][i]) for i,j in enumerate(reg['jobs'])];before=rep['before'];after=rep['after'];steps=rep['steps'];need(len(steps)==reg['training_steps']==12 and all(before[k]!=after[k] for k in ('raw','optimizer','swa')) and after['samples']-before['samples']==12*8 and after['swa_count']>before['swa_count'],'weight update')
 for i,s in enumerate(steps):need(s['game']==i%2 and len(s['rows'])==8 and max(s['rows'])<forks[s['game']]['seat_rows'] and min(s['rows'])>=0 and s['metrics']['samples']==before['samples']+8*(i+1) and math.isfinite(s['metrics']['loss_sum']),'batch')
 dup=read(ff['comparison']);need(H(ff['checkpoint'].read_bytes())==rep['checkpoint_sha']==H(ff['repeat_checkpoint'].read_bytes()) and H(ff['repeat_training'].read_bytes())==H(ff['training'].read_bytes()) and dup['bytes_equal'] and all(dup['fields_equal'].values()),'update could not be reproduced')
 pair=read(ff['native']);reg2=read(ff['native_reg']);intent=read(ff['intent']);bind=read(ff['preflight']);need(reg2['training_report_sha']==H(ff['training'].read_bytes()) and reg2['weights']==dict(parent=reg['base_sha'],offspring=rep['checkpoint_sha']) and reg2['intent_sha']==H(ff['intent'].read_bytes()) and intent['training_plan_sha']==rep['registration_sha'] and bind['actual_checkpoint_sha']==bind['declared_checkpoint_sha']==rep['checkpoint_sha'],'offspring evaluation lineage')
 need(compare(ff['native'].parent)==pair and not pair['promote'],'original starts');summary=dict(forks=forks,actual_steps=len(steps),presentations=after['samples']-before['samples'],student=rep['checkpoint_sha'],repeat_identical=True,ordinary=pair['arms_compact'],shared_valid=pair['shared_valid'],paired_outcomes=pair['paired_outcomes'],actual_safety={k:z['guard_evidence'] for k,z in pair['arms'].items()})
 return dict(schema='katatank-bound-fork-search-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=summary,scope='Two course starts and one actual verified original optimizer update; exact repeated search and training. Separate responsive original eight-map development roster, not fresh blind or source-site proof.',may_promote=False,open=[dict(id='ORDINARY_TRANSFER_AFTER_FORK_SEARCH',diagnosis='Course MCTS can produce real legal policy/value/TD targets. These two selected training forks are not representative of ordinary start states; their scores alone cannot enter the win ledger.',acceptance='Add genuinely diverse pre-contact movement training roots and an initialization that retains state-dependent outputs. Separately re-evaluate complete responsive original games with strict clocks, and never use ordinary-match results as fork labels.')])
