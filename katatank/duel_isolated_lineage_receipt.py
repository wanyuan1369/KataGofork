"""Pure-Python R71 verifier. No pickle, opponent, RNG deserialization, or replay upload."""
import collections,json,math,re
from pathlib import Path
from katatank.duel_course_review import H,inside,read,need
from katatank.duel_ray_receipt import numeric
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-independent-initialization-course-v1'
def digest(p):return H(p.read_bytes())
def prog(x,i,refs,order):
 steps=x['steps'];b=x['before'];e=x['final'];need(x['seed']==i and b['samples']==0 and b['swa_count']==0 and len(steps)==len(order)==192 and e['samples']==1536 and e['swa_count']==16 and x['resume_equal'] is True,'not actual isolated training')
 need(all(e[k]!=b[k] for k in ('optimizer','raw','swa')) and len({s['raw'] for s in (b,e)})==2,'no effective update')
 for ix,((sid,rows),s) in enumerate(zip(order,steps)):
  need(0<=sid<len(refs) and len(rows)==8 and all(type(y)==int and 0<=y<refs[sid]['rows'] for y in rows) and s['step']==ix+1 and s['source_index']==sid and s['rows']==rows and s['metrics']['samples']==8*(ix+1) and math.isfinite(s['metrics']['loss_sum']) and all(math.isfinite(z) and z>=0 for z in s['gradients'].values()),'unproved optimizer step')
 dd=list(x['blocks']);need([u['step'] for u in dd]==[0,48,96,144,192] and dd[0]['state']==b and dd[-1]['state']==e,'incomplete block monitoring')
 for t in dd:
  for a,n in zip(t['diagnostics'],[191,61]):
   ys=a['actions'];need(len(ys)==len(a['targets'])==n and len(a['channel_positive'])==8 and all(0<=v<=n for v in a['channel_positive']) and a['distinct']==len(set(ys)) and a['exact']==sum(u==v for u,v in zip(ys,a['targets'])),'wrong diagnostic rows')
 f,l=[u['diagnostics'][0] for u in (dd[0],dd[-1])]
 return dict(samples=e['samples'],steps=len(steps),swa=e['swa_count'],initial_fp=b['raw'],final_fp=e['raw'],first_nonzero_gradients=sum(v>0 for v in steps[0]['gradients'].values()),active_191=[[sum(a>0 for a in r['diagnostics'][0]['channel_positive']),r['diagnostics'][0]['policy_rank']] for r in dd],actions_191=[f['distinct'],l['distinct']],changed_191=sum(a!=z for a,z in zip(f['actions'],l['actions'])))
def match(g,fu,tape):
 need(len(fu)==len(tape)==(g['tick']+3)//4 and fu and all(x['tick']==y[0]==i*4 for i,(x,y) in enumerate(zip(fu,tape))),'truncated tape')
 seat=g['seat'];need(seat in (0,1) and all(bool(t[1][seat].get('fire',False))==bool(f['request']) for t,f in zip(tape,fu)),'requested action not executed')
 delayed=[z['tick'] for z in fu if z['decision_ms']>100];valid=not delayed
 need(g['timeout_ticks']==delayed and g['valid']==valid and abs(max(a['decision_ms'] for a in fu)-g['decision_ms']['max'])<1e-8 and all(math.isfinite(a['decision_ms']) and a['decision_ms']>=0 for a in fu),'deadline miscount')
 ev=g['events'];other=[e['tick'] for e in ev if e['owner']==1-seat and e['victim']==seat];need(g['first_enemy']==min(other,default=None),'unbound first damage');new=[q for q in ev if q['owner']==seat and q['victim']==1-seat];own=[q for q in ev if q['owner']==seat and q['victim']==seat]
 need(sum(z['emitted'] for z in fu)==g['shots'] and len(new)==g['hits'] and len(own)==g['self_hits'] and sum(bool(z['request']) for z in fu)==g['requests'],'event count')
 pre=[z for z in fu if z['tick']>=60 and (g['first_enemy'] is None or z['tick']<g['first_enemy'])]
 need(sum(bool(z['legal_fire_ids']) for z in pre)==g['pre_enemy_certified'],'pre-injury timing')
 return dict(valid=valid,win=g['score']==100,loss=g['score']==0,shots=g['shots'],hits=g['hits'],self_hits=g['self_hits'],pre_window=g['pre_enemy_certified'])
def run(root,manifest,parent):
 root=Path(root).resolve();manifest=Path(manifest);m=read(manifest);need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and m['id']=='FreshOriginalThreeSeeds','basis');f={}
 for name,v in m['artifacts'].items():
  p=inside(root,v['file']);need(digest(p)==v['sha256'],'bad file '+name);f[name]=p
 reg=read(f['reg']);report=read(f['eval']);roster=read(f['roster']);inputs=read(f['verified']);order=read(f['order']);maps=read(f['maps'])
 seeds=reg['init_seeds'];need(seeds==[711228,711229,711230] and reg['source']==report['source'] and reg['source']['dirty'] is False and reg['feature']=='katatank-public-subcell-v2' and reg['steps']==192 and reg['batch']==8 and reg['lr_scale']==1.0 and digest(f['reg'])==report['registration_sha'] and digest(f['maps'])==reg['new_map_file_sha'] and digest(f['roster'])==report['roster_sha'],'wrong registered comparison')
 geoms=[H(json.dumps(x['map'],sort_keys=True,separators=(',',':')).encode()) for x in maps];need(geoms==reg['new_maps']==[x['map_sha256'] for x in maps] and len(set(geoms))==3 and not set(geoms)&{x['geometry'] for x in inputs} and len(set(g['seed'] for g in maps))==3,'wrong or overlapping map')
 xx=read(f['exclude']);prior=inside(root,'r70-fire-coverage/registration.json');pr=read(prior)
 need(xx['prior_registration_sha']==digest(prior) and xx['refs']==reg['exclusion_metadata']==pr['exclusions'] and len(set(xx['known_tokens']))>=pr['exclusion_token_count'] and set(geoms).isdisjoint(xx['known_tokens']) and set(pr['new_map_sha'])<=set(xx['known_tokens']),'known evaluation geometry/metadata')
 need(len(inputs)==len(reg['inputs'])==4 and reg['schedule']==[0,1,2,3,1,2,3,1] and all(v[0]==reg['schedule'][i%8] and all(z%2==(0 if k<4 else 1) for k,z in enumerate(v[1])) for i,v in enumerate(order)),'source count or seat balance');ff=[]
 for j,(v,a) in enumerate(zip(inputs,reg['inputs'])):
  need(all(v[k]==vv for k,vv in a.items()) and v['replayed'] is True and v['original_trace']==v['repeat_trace'] and v['original_npz']==v['repeat_npz'],'unverified source')
  p=inside(root,v['folder']+'/verified.npz');need(digest(p)==v['data_sha'],'forged source');n=v['rows'];vs=numeric(p,'search_visits',(n,37),'<i4','i');fire=[sum(w for k,w in enumerate(r) if is_fire(k)) for r in vs];need(v['fire_visits']==sum(fire) and v['fire_visited_rows']==sum(z>0 for z in fire) and v['multiaction_rows']==sum(sum(y>0 for y in r)>1 for r in vs),'inconsistent visits');ff.append(dict(rows=n,fire_rows=v['fire_visited_rows'],fire_visits=sum(fire),family=v['family']))
 fit={};arms=collections.defaultdict(collections.Counter);keys=set()
 for seed in seeds:
  s=str(seed);x=read(f['fit'+s]);rr=roster[s];need(x['source']==reg['source'] and x['registration_sha']==digest(f['reg']) and x['sample_order_sha']==digest(f['order']) and x['input_receipt_sha']==digest(f['verified']) and rr['fit_sha']==digest(f['fit'+s]) and rr['init_sha']==x['init_sha']==digest(f['init'+s]) and rr['trained_sha']==x['trained_sha']==digest(f['trained'+s]),'unbound weights')
  fit[s]=prog(x,seed,inputs,order)
 for g in report['facts']:
  s=str(g['seed']);a=g['arm'];ix=g['index'];seat=g['seat'];key=s+'-'+a+'-'+str(ix)+'-'+str(seat);need(key not in keys and int(s) in seeds and a in ('init','trained') and ix in range(len(maps)) and g['map']==geoms[ix] and g['game_seed']==maps[ix]['seed'] and g['model_sha']==roster[s][a+'_sha'],'foreign or duplicate matchup');keys.add(key)
  p=f['eval'].parent;u=p/(key+'-funnel.json');t=p/(key+'-tape.json');need(digest(u)==g['funnel_sha'] and digest(t)==g['tape_sha'],'missing game traces');q=match(g,read(u),read(t));z=arms[s+'-'+a];z['attempts']+=1
  if q.pop('valid'):
   z['valid']+=1
   for k,v in q.items():z[k]+=v
  else:z['invalid']+=1
 need(len(keys)==36 and len(arms)==6 and all(z['attempts']==6 for z in arms.values()) and len({z['initial_fp'] for z in fit.values()})==3,'incomplete independent seed panel')
 return dict(schema='katatank-new-initialization-study-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=digest(manifest),facts=dict(sources=ff,seeds=fit,arms={k:dict(v) for k,v in arms.items()}),scope='Three disjoint initial weight draws with shared four historical own-game search datasets; exact optimizer order, checkpoints, action tapes and strict elapsed deadlines. Own-game development only, no Baby evaluation or strength promotion. Numeric policy rank is reported by original trainer; channel activity and exact choices are distinct diagnostics.',may_promote=False,open=[dict(id='NEW_LINEAGE_EARLY_SEARCH_MASS',diagnosis='Only eleven of 7180 historical seat rows had any search visits to fire. Three initialized networks received real updates but none won the unseen responsive course; all certified requests occurred after the first opponent hit.',acceptance='Collect useful approach and timing actions with the same fresh model in its own new registered search games. Train a separate child on that exact data; compare to the same fresh baseline on whole unseen responsive maps with both seats and strict deadlines. Retain negative courses and no-harm controls. Do not spend the formal blind set yet.')])
