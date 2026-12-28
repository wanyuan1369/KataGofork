"""New long-approach own virtual game geometry curriculum. No external game
sources, old evaluation tapes/maps, Baby or official holdout inputs.
"""
import argparse,json,math,time,tempfile,collections
from pathlib import Path
import numpy as np,torch
from katatank.duel_beam_multicourse import game
from katatank.duel_beam_course import initial,native
from katatank.duel_frontload_course import geom,sources
from katatank.duel_provenance import identity
from katatank.nn_features import ACTIONS,encode_public,FEATURE_SCHEMA
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.duel_event_oracle import Oracle
from katatank.duel_2p_pool import sha
BASE='d51017619704236a5b78a80ece8188a45e739625f1c0178852c9309317398b6a'
FP='11e69a5006b0953d2e8a4611185aab5c2dcc6a7d0cb720181430079cef452912'
def create():
 rng=np.random.default_rng(69281283);rows=[]
 # Wider than old near/medium courses, not ordinary official spawn geometry.
 # Four train open-centered layouts with obstacle routes offset from the
 # starting line, and two independently generated bridge holdout geometries.
 for i,d in enumerate((320,500,320,500,380,460)):
    w,hh=1728,1152;cx,cy=864.,576.;angle=float(rng.uniform(-math.pi,math.pi));u,v=math.cos(angle),math.sin(angle);nx,ny=-v,u
    ol=[dict(x=x,y=y) for x,y in ((0,0),(w,0),(w,hh),(0,hh))];walls=[dict(x1=x,y1=y,x2=x2,y2=y2,border=True) for (x,y),(x2,y2) in zip([(0,0),(w,0),(w,hh),(0,hh)],[(w,0),(w,hh),(0,hh),(0,0)])]
    # Two training shapes per relative range: peripheral cover and a parallel
    # obstacle route. Central line is clear so the virtual opponent need not
    # suicide against a blocking wall.
    for sign in (-1,1):
       offset=float(rng.integers(105,170)) if i%2 else float(rng.integers(190,260));cx2=cx+nx*sign*offset;cy2=cy+ny*sign*offset
       length=float(rng.integers(80,145));walls.append(dict(x1=cx2-u*length/2,y1=cy2-v*length/2,x2=cx2+u*length/2,y2=cy2+v*length/2,border=False))
    for sx,sy in ((1,-1),(-1,1)):
       x=cx+sx*float(rng.integers(370,520));y=cy+sy*float(rng.integers(270,360));walls.append(dict(x1=x,y1=y,x2=x+sx*float(rng.integers(30,80)),y2=y+sy*float(rng.integers(40,75)),border=False))
    p=(cx-u*d/2,cy-v*d/2);q=(cx+u*d/2,cy+v*d/2);sign=(-1 if i%2 else 1)
    head0=(.48,.85,1.05,.62,.72,1.18)[i]*sign;head1=(-.92,-.35,-.66,-1.03,-.45,-.8)[i]*sign
    m=dict(width=w,height=hh,outline=ol,walls=walls,nodes=[])
    rows.append(dict(index=i,map=m,map_sha256=geom(m),split='train' if i<4 else 'holdout',spawns=[dict(x=p[0],y=p[1],angle=angle+head0),dict(x=q[0],y=q[1],angle=angle+math.pi+head1)],seed=int(rng.integers(1,2**31)),stratum=dict(distance=d,parallel_obstacles=i%2==1,heading_offsets=[head0,head1])))
 return rows
def details(stat,funnel):
 first=stat['first_enemy'];before=[v for v in funnel if v['tick']>=60 and (first is None or v['tick']<=first)]
 firstwin=next((v['tick'] for v in funnel if v['legal_fire_ids']),None)
 return dict(active_decisions=sum(v['tick']>=60 for v in funnel),pre_enemy_decisions=len(before),pre_enemy_certified=sum(bool(v['legal_fire_ids']) for v in before),pre_enemy_requests=sum(v['request'] for v in before),pre_enemy_emitted=sum(v['emitted'] for v in before),first_window=firstwin)
def main(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);out=Path(a.out);out.mkdir(exist_ok=False);code=identity()
 if code['dirty'] or FEATURE_SCHEMA!='katatank-public-subcell-v2' or code['fire_profile']!='locked-flight-2p-v3' or sha(a.checkpoint)!=BASE:raise ValueError('base')
 t=load_checkpoint(a.checkpoint,expected_config='b2c16',expected_optimizer='SGD');m=t.model.eval()
 if model_fingerprint(m)!=FP or t.swa_model is None:raise ValueError('original model')
 rows=create();known,refs=sources(a);gh=[r['map_sha256'] for r in rows]
 if known&set(gh) or len(set(gh))!=6:raise ValueError('geometry overlap')
 train=out/'train-maps.json';train.write_text(json.dumps(rows[:4],indent=2));hold=out/'registered-heldout.json';hold.write_text(json.dumps(rows[4:],indent=2))
 reg=dict(source=code,base_sha=BASE,base_fingerprint=FP,feature=FEATURE_SCHEMA,seed=69281283,train=gh[:4],holdout=gh[4:],train_file_sha=sha(train),holdout_file_sha=sha(hold),exclusions=refs,known_exclusions=len(known),scope='new original bridge geometry 320/500 initial separation, center open parallel cover; not official ordinary spawn. Original V3 and complete referee. R64 d510 prior had no standard Baby win and is not asserted best.',teacher='same original own dynamic responsive rival, finite native beam depth4 width3 planning up to tick540; exact public legal masks',gate='teacher score improves, active actual enemy hit improves, zero self projectile damage, no enemy self damage, >=1 actual certified window before first enemy injury and pre-injury window count increases; collect changed actual own movement actions before first certified window and actual changed certified fire before first active hit (not visits). At least2 positive geometries, both seats, 12 labels strictly before/window opening; otherwise no fit, no heldout.')
 (out/'registration.json').write_text(json.dumps(reg,indent=2))
 facts=[];dataset=[]
 with tempfile.TemporaryDirectory() as temp:
  oracle=Oracle(temp)
  for r in rows[:4]:
   for seat in (0,1):
    folder=out/f"{r['index']}-{seat}";folder.mkdir();fact=dict(index=r['index'],seat=seat,map=r['map_sha256'],stratum=r['stratum'])
    changed=[]
    for mode in ('baseline','teacher'):
       tape,trees,c,f,funnel=game(oracle,r,seat,m,mode=='teacher')
       p=folder/(mode+'.json');p.write_text(json.dumps(tape,separators=(',',':')));f['tape_sha']=sha(p)
       q=folder/(mode+'-funnel.json');q.write_text(json.dumps(funnel,separators=(',',':')));f['funnel_sha']=sha(q);f.update(details(f,funnel))
       if mode=='teacher':
          rp=folder/'tree.json';rp.write_text(json.dumps(trees,separators=(',',':')));f['tree_sha']=sha(rp);changed=c
       # strict independent replay with policy-side V3 action validation
       ar=initial(r)
       for tick,acts in tape:
          o,cfg=ar.observation(seat);mask=encode_public(o,cfg)[2]
          if ar.tick!=tick or not mask[ACTIONS.index(acts[seat])]:raise ValueError('native replay/guard')
          ar.advance(acts)
       if not ar.terminal or native(ar)!=f['terminal']:raise ValueError('terminal')
       fact[mode]=f
    b,t=fact['baseline'],fact['teacher']
    good=t['score']>b['score'] and t['hits']>b['hits'] and t['self_hits']==0 and t['enemy_self_hits']==0 and t['pre_enemy_certified']>b['pre_enemy_certified'] and t['first_window'] is not None and (t['first_enemy'] is None or t['first_window']<=t['first_enemy'])
    accepted=[]
    if good:
       for tick,enc,idx,base,vis,eligible in changed:
          if tick<t['first_window'] or (ACTIONS[idx].get('fire',False) and t['first_own'] is not None and tick<=t['first_own']):
             accepted.append((*enc,idx,t['score'],r['map_sha256'],seat,tick,vis,eligible))
    fact.update(positive=good,changed_rows=len(changed),accepted_rows=len(accepted),prewindow_labels=sum(not ACTIONS[int(v[5])].get('fire',False) for v in accepted),fire_labels=sum(bool(ACTIONS[int(v[5])].get('fire')) for v in accepted))
    if accepted:
       p=folder/'course.npz';np.savez_compressed(p,**{str(i):v for i,v in enumerate(map(np.stack,zip(*accepted)))});fact['course_sha']=sha(p)
       dataset.extend(accepted)
    (folder/'report.json').write_text(json.dumps(fact,indent=2));facts.append(fact)
    print(r['index'],seat,'score',b['score'],t['score'],'windows_pre',b['pre_enemy_certified'],t['pre_enemy_certified'],'hits',b['hits'],t['hits'],'self',t['self_hits'],'positive',good,'rows',len(accepted),flush=True)
    (out/'partial.json').write_text(json.dumps([dict(index=x['index'],seat=x['seat'],baseline=x['baseline']['score'],teacher=x['teacher']['score'],positive=x['positive'],accepted_rows=x['accepted_rows'])for x in facts],indent=2))
 support=dict(rows=len(dataset),maps=sorted({x[7] for x in dataset}),seats=sorted({x[8] for x in dataset}),positive_games=sum(x['positive'] for x in facts),movement_labels=sum(not ACTIONS[int(x[5])].get('fire',False) for x in dataset),fire_labels=sum(bool(ACTIONS[int(x[5])].get('fire')) for x in dataset))
 rep=dict(source=code,registration_sha=sha(out/'registration.json'),support=support,fit_allowed=len(dataset)>=12 and len(support['maps'])>=2 and support['seats']==[0,1] and support['movement_labels']>=12,facts=[dict(index=f['index'],seat=f['seat'],report_sha=sha(out/f"{f['index']}-{f['seat']}"/'report.json'))for f in facts],holdout_opened=False)
 if dataset:
    p=out/'course.npz';np.savez_compressed(p,**{str(i):v for i,v in enumerate(map(np.stack,zip(*dataset)))});rep['course_sha']=sha(p)
 (out/'report.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);p.add_argument('--exclude',nargs='+',required=True);main(p.parse_args())
