"""Re-encode all genuine R79 guide PVT rows under egocentric-v1 only.
No model creation/weights, no search/target changes, no new evaluation.
"""
import argparse,collections,gzip,hashlib,itertools,json,math,tempfile
from copy import deepcopy
from pathlib import Path
import numpy as np
from katatank.duel_frontload_course import initial,native,rival
from katatank.nn_features import ACTIONS,FEATURE_SCHEMA,encode_public,encode_subcell_v2_reference
from katatank.duel_egocentric_features import ego_spatial,frame
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.duel_provenance import identity
from katatank.td_targets import build_td,mixture,factors
from katatank.policy_target_schema import COURSE80_SCHEMA,COURSE80_SOURCE,COURSE80_INDEX_SHA,COURSE80_LABELS,LCB_PROFILE,validate_targets
from katatank.duel_safe_fire import point_segment
REG='8534a1ca7abedefe8b88be458b853c33eead3fff59ed54113f443deb33f5ce84'
REPORT='9b21ebb35c4da5a48fff4acd20febcc972566c6535f89937f083687f746bf45d'
INDEX='9183173bf3e99b3ee95b0070501d55075c35c700c09982f8b1254dda2556058c'
CENSUS='118791c46e9581161e7a299f794319f0ee20b7387f034f2a351fbc1d2e3b82b1'
OLD='katatank-public-subcell-v2';NEW='katatank-public-egocentric19-v1';CONVERSION='katatank-r85-egocentric-input-migration-v1';SOURCE='r79_verified_label_preserving_ego_reencoding'
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS]);PERM=np.array([ACTIONS.index(dict(a,turn=-a['turn']) if 'turn' in a else a) for a in ACTIONS])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def H(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(p.read_bytes())
def put(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def jd(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def sig(xs):
 h=hashlib.sha256()
 for x in xs:
  a=np.asarray(x);h.update(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes())
 return h.hexdigest()
def label_digest(d):
 h=hashlib.sha256()
 for k in sorted(d):
  if k in ('spatial','cell'):continue
  h.update(k.encode()+sig([d[k]]).encode())
 return h.hexdigest()
def register(w,out):
 assert FEATURE_SCHEMA==NEW and identity()['fire_profile']=='locked-flight-2p-v3' and not identity()['dirty']
 d=w/'r79-course';out.mkdir(exist_ok=False)
 assert [sha(d/v) for v in ('registration.json','prefix-12-report.json','verified-final-index.json','course-census.json')]==[REG,REPORT,INDEX,CENSUS]
 reg=read(d/'registration.json');rep=read(d/'prefix-12-report.json');idx=read(d/'verified-final-index.json')
 evidence={(x['map'],x['seat'],x['mode']):x for x in idx['facts']};assert len(evidence)==48 and idx['counts']['td_rows']==971
 entries=[]
 for r in reg['maps']:
  for s in (0,1):
   k=(r['map_sha'],s,'guide');f=next(x for x in rep['rows'] if (x['map'],x['seat'],x['mode'])==k);e=evidence[k];p=d/f"full-{r['index']}-{s}-guide"
   assert f['terminal'] and e['terminal'] and f['td_rows']==e['td_rows'] and sha(p/'actual-search.npz')==f['labels_sha']==e['labels_sha'] and sha(p/'trace.json.gz')==f['trace_sha']==e['trace_sha']
   entries.append(dict(index=r['index'],map=r['map_sha'],seat=s,rows=e['td_rows'],labels_sha=e['labels_sha'],trace_sha=e['trace_sha'],report_sha=sha(p/'report.json'),points=e['points']))
 assert len(entries)==24 and sum(x['rows'] for x in entries)==580
 put(out/'registration.json',dict(source=identity(),old_schema=OLD,new_schema=NEW,target_schema=CONVERSION,target_source=SOURCE,archive_reg=REG,archive_report=REPORT,archive_index=INDEX,archive_census=CENSUS,entries=entries,projection='p_ego=R(-self.angle)(p-self.xy); max radial full public envelope radius R, cell R/9, edges +/-9.5cell, center180; convex polygon/cell SAT, exact segment/cell intersection, public zone outline checked against center scaling. Old143 global unchanged; old world V3 legal mask unchanged; only spatial and cell replaced. Finite grid lossy, same-cell aggregates, no hidden state.',tests='All580 original C terminal/TD/processed/labels; each row proper rotation .37rad+translated bounding box and x reflection, compare spatial and reflected action permutation. Actual hidden-twin first root per game, plus first public-projectile root where available, compare identical public outputs. Synthetic near-wall+shrink+velocity fixture with original zone geometry; old checkpoint schema refusal, no weight application. Same-mask opposite bearing threshold0.18rad and exact spatial/cell alias pairs; direction decoding descriptive, no policy or strength test.',scope='All24 actual guide source R79 complete trajectories, no control training, no data selection. Future training admission must use explicit new schema and fresh initialization. No weights or policy training here.'))
 print('R85_REGISTER',len(entries),sum(x['rows'] for x in entries),flush=True)
def transform(obs,theta=None,reflect=False):
 o=deepcopy(obs);m=o['map'];W=float(m['width'])
 if reflect:
  def v(x,y):return -float(x),float(y)
  def p(x,y):return W-float(x),float(y)
  def ang(a):return math.pi-float(a)
 else:
  c,s=math.cos(theta),math.sin(theta)
  def v(x,y):return c*float(x)-s*float(y),s*float(x)+c*float(y)
  verts=[v(t['x'],t['y']) for t in m['outline']];minx=min(x for x,y in verts);miny=min(y for x,y in verts)
  def p(x,y):
   a,b=v(x,y);return a-minx,b-miny
  def ang(a):return float(a)+theta
 def xy(q):q['x'],q['y']=p(q['x'],q['y'])
 for t in o['players']+[o['self']]:xy(t);t['angle']=ang(t['angle'])
 for b in o['bullets']:xy(b);b['vx'],b['vy']=v(b['vx'],b['vy'])
 for q in m['outline']+m['nodes']:xy(q)
 for w in m['walls']:
  w['x1'],w['y1']=p(w['x1'],w['y1']);w['x2'],w['y2']=p(w['x2'],w['y2'])
  if reflect:w['x1'],w['x2']=w['x2'],w['x1'];w['y1'],w['y2']=w['y2'],w['y1']
 z=o['zone'];z['cx'],z['cy']=p(z['cx'],z['cy'])
 for q in z['outline']:xy(q)
 if reflect:m['outline'].reverse();z['outline'].reverse()
 else:
  m['width']=max(t['x'] for t in m['outline']);m['height']=max(t['y'] for t in m['outline'])
 xy(o['capacityPickup']);return o
def expected_reflect(sp):
 r=sp[:,::-1,:].copy();r[[7,13]]*=-1;return r
def maxerr(x,y):return float(np.max(np.abs(x.astype(np.float64)-y.astype(np.float64))))
def rotor_checks(o,c,sp):
 rotate=transform(o,.37);s1,_=ego_spatial(rotate,c)
 mir=transform(o,reflect=True);s2,_=ego_spatial(mir,c)
 return maxerr(sp,s1),maxerr(expected_reflect(sp),s2),mir
def hidden_twin(a,seat):
 clone=a.clone();S=clone.match.S;t=S.tanks[seat]
 t.cooldown=int(t.cooldown)+1;t.kills=int(t.kills)+1
 # Hidden trajectory metadata stays out of public input. Do not modify live/HP.
 for b in S.bullets:
  if b.active:b.bounces=int(b.bounces)+1;break
 o,c=a.observation(seat);q,d=clone.observation(seat);assert native(clone)!=native(a) and o==q and c==d
 x=encode_public(o,c);y=encode_public(q,d);assert all(np.array_equal(v,u) for v,u in zip(x,y));return dict(root_sha=native(a),hidden_twin_sha=native(clone),feature_sha=sig(x),bullet_count=len(o['bullets']))
def fixture(r):
 a=initial(r)
 for _ in range(15):a.advance([{},{}])
 o,c=a.observation(0);o=deepcopy(o)
 m=o['map'];me=o['self'];oldid=me['id'];me['x']=20.;me['y']=m['height']*.41;me['angle']=.37
 for p in o['players']:
  if p['id']==oldid:p.update(x=me['x'],y=me['y'],angle=me['angle'])
 # Explicitly synthetic public shrink and projectile fixture, not another game.
 z=o['zone'];z['scale']=.32;z['outline']=[dict(x=z['cx']+.32*(p['x']-z['cx']),y=z['cy']+.32*(p['y']-z['cy'])) for p in m['outline']]
 o['bullets']=[dict(x=me['x']+43,y=me['y']+9,vx=119.,vy=-63.,ownerId=oldid,age=.34,color='fixture',tankType=me['tankType'])]
 sp,i,meta=ego_spatial(o,c,audit=True);assert i==180 and sp[4,9,9]==1 and meta['zone_cells']<meta['board_cells'] and meta['sprites_outside_board_mask']==0 and all(n>0 for n in meta['wall_counts'])
 norm,vec,*_=frame(o);vx,vy=vec(119.,-63.);assert np.isclose(sp[6].sum(),vx/250) and np.isclose(sp[7].sum(),vy/250) and np.isclose(sp[5].sum(),.05)
 er1,er2,_=rotor_checks(o,c,sp);assert max(er1,er2)<2e-7
 x=encode_public(o,c);assert all(not x[2][j] for j in range(7,len(ACTIONS)) if ACTIONS[j]['fire'] or ACTIONS[j]['move']!=0)
 # Negative observable projectile change, not hidden metadata.
 q=deepcopy(o);q['bullets'][0]['vy']+=11.;newsp,_=ego_spatial(q,c);assert not np.array_equal(sp,newsp)
 q=deepcopy(o);q['players'].append(deepcopy(q['players'][1]))
 try:ego_spatial(q,c)
 except ValueError:pass
 else:raise AssertionError('invalid three player frame accepted')
 return dict(scope='synthetic public fixture near wall, shrink, rotated bullet velocity and two-player rejection; not real game or label',geometry=meta,rotation_error=er1,reflection_error=er2,observable_velocity_change=True,invalid_three_player_rejected=True,own_bullet_mask_verified=True)
def run(w,out):
 plan=read(out/'registration.json');assert FEATURE_SCHEMA==NEW and plan['source']==identity()
 d=w/'r79-course';reg=read(d/'registration.json');assert sha(d/'registration.json')==REG and sha(d/'verified-final-index.json')==INDEX;facts=[];rows=[];rotmax=0.;mirmax=0.;mirror_disagree=[];twins=[];allcounts=collections.Counter()
 with tempfile.TemporaryDirectory() as tmp:
  oracle=Oracle(tmp);tdlib=build_td(Path(tmp)/'td')
  for e in plan['entries']:
   r=reg['maps'][e['index']];seat=e['seat'];p=d/f"full-{e['index']}-{seat}-guide";assert all(sha(p/f)==e[k] for f,k in (('actual-search.npz','labels_sha'),('trace.json.gz','trace_sha'),('report.json','report_sha')))
   sta=read(p/'report.json');z=json.loads(gzip.decompress((p/'trace.json.gz').read_bytes()))
   with np.load(p/'actual-search.npz',allow_pickle=False) as zz:arr={k:zz[k].copy() for k in zz.files}
   meta=COURSE80_LABELS[e['labels_sha']];assert meta[0]==e['map'] and meta[1]==seat and np.array_equal(meta[2],e['points'])
   validate_targets(dict(**arr,schema=COURSE80_SCHEMA,source=COURSE80_SOURCE,hero_seat=seat,conditional_mode='guide',corpus_receipt_sha=COURSE80_INDEX_SHA,course_label_sha=e['labels_sha'],course_map_sha=e['map'],course_batch_receipt_sha=meta[3],target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile='upstream-selfplay1-coverage-diagnostic'))
   a=initial(r)
   for _ in range(15):a.advance([{},{}])
   assert native(a)==r['initial_sha'];newsp=[];newcell=[];rowproof=[];seen_projectile=False;n=len(z['actual']);assert n==e['rows']
   for i,q in enumerate(z['actual']):
    o,c=a.observation(seat);tr=z['search'][i];assert a.tick==q['tick']==tr['tick']==arr['tick'][i] and native(a)==tr['root_sha']
    old=encode_subcell_v2_reference(o,c);new=encode_public(o,c);sp,cell,geo=ego_spatial(o,c,audit=True)
    for k,val in zip(('spatial','global_input','legal','cell','prep'),old):assert np.array_equal(arr[k][i],val)
    assert np.array_equal(new[0],sp) and new[3]==cell==180 and all(np.array_equal(old[k],new[k]) for k in (1,2,4))
    assert np.array_equal(np.flatnonzero(old[2]&FIRE),q['legal_fire_ids'])
    raw=np.zeros(len(ACTIONS),np.int32)
    for pair,v in tr['joint']:assert pair[1-seat]==-1 and new[2][pair[seat]];raw[pair[seat]]+=v
    assert raw.sum()==16 and np.array_equal(raw,arr['search_visits'][i]) and np.array_equal([arr['root_wl'][i],arr['root_nr'][i]],tr['root_values'][seat])
    rr,mm,mir=rotor_checks(o,c,sp);rotmax=max(rotmax,rr);mirmax=max(mirmax,mm);assert max(rr,mm)<2e-7
    mirror_mask=encode_subcell_v2_reference(mir,c)[2]
    if not np.array_equal(new[2][PERM],mirror_mask):mirror_disagree.append(dict(map=e['map'],seat=seat,tick=a.tick,different=np.flatnonzero(new[2][PERM]^mirror_mask).tolist()))
    if i==0 or (not seen_projectile and o['bullets']):
     twins.append(hidden_twin(a,seat));seen_projectile|=bool(o['bullets'])
    me=o['self'];enemy=next(t for t in o['players'] if t['id']!=me['id']);bearing=math.remainder(math.atan2(enemy['y']-me['y'],enemy['x']-me['x'])-me['angle'],math.tau)
    near=min(point_segment(me['x'],me['y'],w['x1'],w['y1'],w['x2'],w['y2']) for w in o['map']['walls'])
    old_enemy=np.argwhere(old[0][10]>0);ego_enemy=np.argwhere(sp[10]>0);assert len(old_enemy)==len(ego_enemy)==1
    rw=dict(map=e['map'],index=e['index'],seat=seat,tick=a.tick,root_sha=native(a),public_sha=H(jd([o,c]).encode()),source_label_sha=e['labels_sha'],old_input_sha=sig(old),new_input_sha=sig(new),mask_sha=sig([old[2]]),old_spatial_cell_sha=sig([old[0],old[3]]),new_spatial_cell_sha=sig([sp,cell]),bearing=bearing,old_world_dy=int(old_enemy[0,0])-int(old[3])//19,new_local_dy=int(ego_enemy[0,0])-9,range=math.hypot(enemy['x']-me['x'],enemy['y']-me['y']),wall_clearance=near,legal_fire_count=len(q['legal_fire_ids']),bullet_count=len(o['bullets']),rotation_abs_error=rr,reflection_abs_error=mm,**geo)
    rows.append(rw);rowproof.append(rw);newsp.append(sp);newcell.append(cell)
    acts=q['actual_joint'];assert acts[seat]==ACTIONS[arr['chosen'][i]] and new[2][arr['chosen'][i]] and acts[1-seat]==rival(*a.observation(1-seat))
    if q['request']:clone=a.clone();clock,num=physics(clone,acts,seat);assert clock==q['clock'] and num==q['emitted']
    ev=oracle.step(a,acts);assert ev==q['events'] and native(a)==q['after_state_sha']
    if q['request']:assert clone.native_state_bytes()==a.native_state_bytes()
    allcounts['rows']+=1;allcounts['terminal_label_rows']+=1;allcounts['sprites_outside_board_mask']+=geo['sprites_outside_board_mask']
   assert a.terminal and native(a)==sta['end_sha'];pts,_=a.scores();assert [pts[s] for s in (0,1)]==e['points'] and np.array_equal(arr['terminal_points'],e['points'])
   w1=(np.clip(arr['root_wl'],-1,1)+1)/2;vals=np.column_stack((w1,1-w1,np.zeros_like(w1)));ps=pts[seat]/100;vals=np.vstack((vals,[ps,1-ps,0.]));td=np.stack([[mixture(tdlib,vals,i,f) for f in factors(361)] for i in range(n)]);assert np.array_equal(td,arr['td'])
   converted={k:v.copy() for k,v in arr.items()};converted['spatial']=np.stack(newsp);converted['cell']=np.asarray(newcell,dtype=arr['cell'].dtype)
   digest=label_digest(arr);assert digest==label_digest(converted) and all(np.array_equal(v,converted[k]) for k,v in arr.items() if k not in ('spatial','cell'))
   q=out/f"{e['index']}-{seat}-guide.npz";np.savez_compressed(q,**converted,schema=CONVERSION,source=SOURCE,input_feature_schema=NEW,origin_feature_schema=OLD,origin_labels_sha=e['labels_sha'],origin_trace_sha=e['trace_sha'],origin_label_schema=COURSE80_SCHEMA,origin_label_source=COURSE80_SOURCE,nonspatial_digest=digest,conversion_registration_sha=sha(out/'registration.json'))
   facts.append(dict(**e,converted_sha=sha(q),file=q.name,nonspatial_digest=digest,old_spatial_shape=list(arr['spatial'].shape),new_spatial_shape=list(converted['spatial'].shape),terminal_sha=native(a),global_exact=True,legal_exact=True,actual_labels_exact=True,td_exact=True))
   print('R85_CONVERT',e['index'],seat,n,flush=True)
 assert len(rows)==580 and len(facts)==24
 # Same-mask opposite relative bearing comparison, spatial+cell only; the
 # global already contains relative heading and is deliberately unchanged.
 groups=collections.defaultdict(list)
 for i,x in enumerate(rows):groups[x['mask_sha']].append(i)
 stats=collections.Counter();examples=[]
 def sg(b):return 1 if b>=.18 else -1 if b<=-.18 else 0
 for ids in groups.values():
  for i,j in itertools.combinations(ids,2):
   x,y=rows[i],rows[j]
   if sg(x['bearing'])*sg(y['bearing'])!=-1:continue
   stats['opposite_same_mask']+=1
   old=x['old_spatial_cell_sha']==y['old_spatial_cell_sha'];new=x['new_spatial_cell_sha']==y['new_spatial_cell_sha']
   stats['old_spatial_alias']+=int(old);stats['new_spatial_alias']+=int(new);stats['resolved_old_alias']+=int(old and not new);stats['introduced_new_alias']+=int(new and not old)
   if old and not new and len(examples)<16:examples.append([i,j])
 eligible=[x for x in rows if sg(x['bearing'])]
 for k in ('old_world_dy','new_local_dy'):
  stats[k+'_correct']=sum(int(np.sign(x[k]))==sg(x['bearing']) for x in eligible);stats[k+'_zero']=sum(x[k]==0 for x in eligible)
 stats['bearing_label_rows']=len(eligible)
 synt=fixture(reg['maps'][0]);assert np.array_equal(PERM[PERM],np.arange(len(ACTIONS)))
 # Probe actual checkpoint refusal: safe metadata parsing only; schema check
 # precedes model creation or applying weights. No new model/weights.
 from katatank.checkpoint import load_checkpoint
 try:load_checkpoint(w/'r71-isolated-lineage/711228-init.ckpt')
 except ValueError as exc:assert 'schema/source/IO' in str(exc);rejection=str(exc)
 else:raise AssertionError('old weight schema accepted')
 put(out/'rows.json',rows);put(out/'report.json',dict(source=identity(),registration_sha=sha(out/'registration.json'),facts=facts,counts=dict(allcounts),old_input_schema=OLD,new_input_schema=NEW,new_data_schema=CONVERSION,all24_terminal=True,all580_td_and_labels_exact=True,old_checkpoint_rejected_before_model_load=rejection,rotation_max_abs_error=rotmax,reflection_max_abs_error=mirmax,world_v3_mirror_disagreements=mirror_disagree,hidden_twin_count=len(twins),hidden_twins=twins,synthetic_fixture=synt,opposite_bearing=dict(stats),resolved_pair_examples=examples,grid=dict(cell_min=min(x['cell'] for x in rows),cell_median=float(np.median([x['cell'] for x in rows])),cell_max=max(x['cell'] for x in rows),board_cells_min=min(x['board_cells'] for x in rows),board_cells_median=float(np.median([x['board_cells'] for x in rows])),board_cells_max=max(x['board_cells'] for x in rows),near_wall_min=min(x['wall_clearance'] for x in rows)),scope='Only projection and centered readout changed; proper rotations/reflections check spatial tensor, not old absolute global invariant. World V3 unchanged; mirror geometry diagnostic not approved trajectory augmentation. Old global already has signed bearing; new spatial directional readout may be coarser. No training, no old weights applied, no strength claim. New conversion schema not admitted by old learner.'))
 print('R85_REPORT',dict(stats),rotmax,mirmax,'mirror mask disagreements',len(mirror_disagree),'twins',len(twins),'rows',len(rows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=('register','run'),required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();(register if a.phase=='register' else run)(a.workspace,a.out)
