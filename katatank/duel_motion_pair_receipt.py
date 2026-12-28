"""R73 complete offline group pairing. Clock deadlines were NOT recorded."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,inside,read,need
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-motion-only-matched-complete-replay-v1'
def game(g,z):
 tp=z['tape'];rows=z['rows'];ev=z['events'];seat=g['seat'];n=len(tp)
 need(n==(g['tick']+3)//4 and all(x[0]==i*4 for i,x in enumerate(tp)) and len(rows)==n-15,'truncated match')
 for q,a in zip(rows,tp[15:]):
  need(q[0]==a[0] and is_fire(q[1])==is_fire(q[2])==bool(a[1][seat].get('fire',False)) and (q[1]==q[2] or g['mode']=='motion' and not is_fire(q[1])) and 0<=q[6]<=1.000001 and q[3]>=0,'firing decision changed or unverified')
 events=[h for h in ev if h['owner']==seat];own=sum(h['victim']==seat for h in events);other=sum(h['victim']!=seat for h in events)
 out=dict(windows=sum(t[3]>0 for t in rows),pre_damage_windows=sum(t[3]>0 and bool(t[4]) for t in rows),requests=sum(is_fire(t[1]) for t in rows),emissions=sum(t[5] for t in rows),hits=other,selfhits=own,changed_motion=sum(t[1]!=t[2] for t in rows))
 need(all(g[k]==v for k,v in out.items()),'original count disagreement')
 return out
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='MotionOnly32Offline' and m['parent_receipt_sha256']==parent,'bad basis');ff={}
 for k,x in m['artifacts'].items():
  p=inside(root,x['file']);need(H(p.read_bytes())==x['sha256'],'changed '+k);ff[k]=p
 r=read(ff['reg']);a=read(ff['report']);audit=read(ff['replay']);need(a['plan_sha']==audit['registration_sha']==H(ff['reg'].read_bytes()) and r['source']['dirty'] is False and r['source']['fire_profile']=='locked-flight-2p-v3' and r['models']=={k:H(ff[k].read_bytes()) for k in ('initial','trained')},'unbound source/weights')
 geos=[H(json.dumps(z['map'],sort_keys=True,separators=(',',':')).encode()) for z in r['maps']];old=read(ff['previous']);extra=read(ff['owned']);known=set(read(ff['exclude'])['known_tokens'])|set(old['new_maps'])|set(extra['test_maps']);need(len(set(geos))==4 and set(geos).isdisjoint(known) and geos==[z['map_sha256'] for z in r['maps']],'map overlap')
 e={tuple([q['generation'],q['index'],q['seat'],q['mode']]):q for q in audit['records']};need(len(e)==len(audit['records'])==len(a['facts'])==32,'missing independent original-C record')
 seen=set();out=collections.defaultdict(collections.Counter)
 for j in a['facts']:
  key=j['generation'],j['index'],j['seat'],j['mode'];gen,i,s,mode=key;need(key in e and key not in seen and i in range(4) and s in (0,1) and gen in ('initial','trained') and mode in ('pure','motion') and j['map']==geos[i],'duplicate or substituted match');seen.add(key)
  g=e[key];need(all(g[t]==j[t] for t in ('data_sha','map','tick','terminal_sha')) and g['emitted']==j['emissions'] and g['score'][str(s)]==j['score'] and g['max_fire_mass_error']<1e-6,'terminal replay mismatch')
  f=ff['reg'].parent/gen/f'{i}-{s}-{mode}.json';need(H(f.read_bytes())==j['data_sha'],'tape bytes changed');z=game(j,read(f));arm=out[gen+'-'+mode];arm['natural_complete']+=1;arm['offline_wins']+=j['score']==100;arm['offline_losses']+=j['score']==0;arm['offline_draws']+=j['score']==50;arm['pre_window_games']+=z['pre_damage_windows']>0;arm.update(z)
 need(len(seen)==32 and seen=={tuple(x) for x in r['schedule']},'missing scheduled games')
 return dict(schema='katatank-motion-only-full-c-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(arms={k:dict(v) for k,v in out.items()},independent_replayed=32,strict_clock_verified_games=0,clock_status='MISSING_ORIGINAL_PER_STEP_CLOCK'),scope='32 natural terminal own-game offline bands; both checkpoint generations, same cruiser type, same responsive rival. Per-step clock missing. Not strict timed games, win gate or ordinary Baby outcome; no new fire decision or safety changes.',may_promote=False,open=[dict(id='MOTION_WINDOW_NOT_ENOUGH_TO_WIN',diagnosis='Only modifying nonfire motion yielded many more legal windows and neural requests, with real hits but no wins on four new matched own-course maps. Original per-step elapsed time was not recorded, so strict deployment scope remains unavailable.',acceptance='Use separate newly generated geometry and real response-aware tree search to learn control decisions before contact, hold safety fixed, record every decision time and terminal replay, train from real P/V/TD, and evaluate pure student on fresh complete games. Never equate additional windows or historical offline losses with timed improvement.')])
