"""Real training and held development turn-policy diagnosis, not a new match."""
import collections,math,json,statistics
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.contract import BATTLE_ACTIONS
SCHEMA='katatank-r145-turn-decision-collapse-v1'
def turn(i):return i>=7 and bool(BATTLE_ACTIONS[i-7][1])
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R145ActualTurnDecodeCollapse' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 s=read(f['stats']);g=read(f['geometry']);r=read(f['training_registration']);t=read(f['training']);o=read(f['order']);need(s['registration_sha']==g['source_reg']==h('training_registration') and s['training_report_sha']==h('training') and s['order_sha']==h('order')==r['order_sha'] and s['steps_sha']==t['steps_sha']==h('steps') and g['trained_sha']==t['trained_sha']==h('student') and g['parent_sha']==r['parent_ck_sha']==h('parent') and g['evaluation_maps_sha']==h('maps') and g['training_rows_sha']==h('training_rows'),'fixed true trained models and whole original chronology')
 E=collections.Counter((game,i) for game,ids in o for i in ids);rows=[json.loads(x) for x in f['training_rows'].read_text().splitlines() if x.strip()];need(len(rows)==3828 and len(E)==3828 and sum(E.values())==10752,'actual diverse chronological row pool, exact exposure')
 A=collections.defaultdict(collections.Counter);seen=set();B=f['training_registration'].parent.parent/'r135-mixed-course'
 for game,rec in enumerate(r['source_rows']):
  z=rec['rows'];p=B/str(2*game)/'learner-view.npz'
  raw=numeric(p,'search_visits',(z,37),'<i4','i');target=numeric(p,'target_int16',(z,37),'<i2','h');actual=numeric(p,'chosen',(z,),'<i8','q');prep=numeric(p,'prep',(z,),'|b1','?')
  for x in (q for q in rows if q['game']==game):
   i=x['row'];key=(game,i);e=E[key];need(key not in seen and 0<=i<z and e==x['exposure'] and x['chosen']==actual[i] and (x['phase']=='prep' if prep[i] else x['phase'] in ('far','contact')),'actual original row key and phase')
   seen.add(key);ra=sum(raw[i][j] for j in range(37) if turn(j))/sum(raw[i]);ta=sum(target[i][j] for j in range(37) if turn(j))/sum(target[i]);top=max(range(37),key=lambda j:target[i][j])
   need(top==x['target_top'] and math.isclose(ra,x['raw_turn_mass'],abs_tol=1e-9) and math.isclose(ta,x['processed_turn_mass'],abs_tol=1e-9),'actual raw and processed original teacher turning decomposition')
   if not prep[i]:
    for cls in ('battle',x['phase']):
     A[cls].update(rows=1,exposure=e,raw_mass=e*ra,target_mass=e*ta,target_turn=e*int(turn(top)),actual_turn=e*int(turn(actual[i])),parent_argmax=e*int(turn(x['parent']['action'])),student_argmax=e*int(turn(x['student']['action'])),student_unique=int(turn(x['student']['action'])))
 b=A['battle'];need(len(seen)==3828 and b['rows']==3708 and b['exposure']==10104 and b['target_turn']==3919 and b['actual_turn']==4129 and b['parent_argmax']==6800 and b['student_argmax']==b['student_unique']==0 and A['far']['exposure']==7397 and A['far']['target_turn']==3780 and math.isclose(b['target_mass']/b['exposure'],.5155104281251842,abs_tol=1e-9),'actual exposure weighted train-set collapse rather than missing turning labels')
 need(g['actual_training_top_match']=={'parent':335,'student':2906} and len(g['evaluation'])==24,'historical fixed 24 roots')
 masses=[];margins=[];turn_actions=0;connected=0;evseen=set();choice=collections.Counter()
 for x in g['evaluation']:
  key=(x['index'],x['seat'],x['tape_arm'],x['tick']);need(key not in evseen and x['tick']<x['first_hurt'],'actual unique old pre-injury roots');evseen.add(key)
  a=x['student'];lo=a['logits'];legal=x['legal'];need(len(lo)==len(legal)==37 and all((v is not None)==k for v,k in zip(lo,legal)),'exact retained masked legal logits')
  ids=[j for j,k in enumerate(legal) if k];mx=max(lo[j] for j in ids);best=max(ids,key=lo.__getitem__);q={j:math.exp(lo[j]-mx) for j in ids};mass=sum(v for j,v in q.items() if turn(j))/sum(q.values());margin=max(lo[j] for j in ids if turn(j))-max(lo[j] for j in ids if not turn(j))
  need(best==a['argmax'] and not turn(best) and math.isclose(mass,a['turn_probability'],abs_tol=2e-7) and math.isclose(margin,a['turn_minus_straight'],abs_tol=1e-7),'actual pure decode math')
  masses.append(mass);margins.append(margin);choice[best]+=1;turn_actions+=turn(x['route']['route_action']);connected+=int(x['route']['bounded_graph_connection'])
 need(choice=={21:22,31:2} and turn_actions==23 and connected==17 and len(evseen)==24,'true fixed old-root diagnostics not game win')
 return dict(schema='katatank-r145-turn-decision-collapse-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(training={k:dict(v) for k,v in A.items()},old_preinjury_roots=24,selected=choice,student_turn_probability_median=statistics.median(masses),student_turn_margin_range=[min(margins),max(margins)],public_route_nonzero_turn=turn_actions,graph_connections=connected,new_games=0),scope='Independently derived exact R139 source-row turn decomposition and weighted actual training exposure, 3828 source rows, 10104 battle exposure. NN frozen parent/student diagnosis all training examples and historical fixed24 prior-development roots, retained logits. Student no turning argmax even IN training while total turn prior is distributed. Public static Graph is diagnostic not a proven winning path. No new games/training, no Baby.',may_promote=False,open=[dict(id='PREINJURY_POLICY_ARGMAX',diagnosis='Teacher actually has 51.55% processed turning mass in10104 battle exposures and3919 turning tops, particularly3780/7397 far. Yet frozen student chooses 0 turns on every3708 battle row and24 old prior-injury roots; total turn probability median62.27% at old roots while every single best turn is below straight. Failure is not merely absent teacher turning or an unseen-map issue.',acceptance='Freeze exact same student weights and unchanged safety mask, compare pure masked argmax versus explicitly sourced probability sampling or legal movement aggregation with seed/clock/full tapes on complete matched raw-response development maps. Do not call prior sampling original MCTS or claim feature change strength without real active wins.')])
