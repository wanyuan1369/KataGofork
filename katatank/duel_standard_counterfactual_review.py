"""Read-only nonpromotion feedback from physics replays. Positive outcomes
against fixed tape do not constitute matches or safe deployable policies."""
from collections import Counter,defaultdict
from pathlib import Path
import json,re
from katatank.duel_course_review import H,inside,need,read
SCHEMA='katatank-original-fixed-command-interventions-v1'
EXPECTED={'registration':'17a38895249faf608c249b71bcb4885da32f4a5af11c77e49010df43f2eb99e5','roots':'cc0d60167ed46daeb39c66311dc5782cd4cafde9658008782dfd86585e56f912','raw':'04c4e650596384d373d2d1145bad1677a86410b2b27bcb9acec97bdf22d506c4','report':'2788a5aefdcd489ace4fbc6e90df5919383619a221434d9da2648e489f243118'}
def jsonl(p):return [json.loads(z) for z in p.read_bytes().splitlines()]
def validate_row(v):
 r=v['root'];s=r['seat'];a=r['original_action'];tick=r['tick'];variant=r['fire_variant']
 need(s in (0,1) and a.get('fire') is False and variant==dict(a,fire=True) and v['same_motion'] and v['intervention'] and r['variant_certified'] is False,'not a single rejected fire bit')
 birth=v['new_projectiles'];need(len(birth)==1 and birth[0]['owner']==s and tick<=birth[0]['tick']<tick+4,'bad event origin');bid=birth[0]['id'];need(bid>=0 and str(bid) not in r['old_active_projectiles'],'old projectile attributed as new')
 clk=v['root_clock'];need(tick==clk[0]['tick'] and [q['tick'] for q in clk]==list(range(tick,tick+len(clk))) and 1<=len(clk)<=4 and sum(q['emitted'] for q in clk)==1 and any(q['tick']==birth[0]['tick'] and q['emitted']==1 for q in clk),'not emitted as claimed')
 eh=v['new_hit_events'];sh=v['new_self_events'];live=v['new_active_at_end'];end=v['counterfactual_end']
 need(end['terminal'] and v['terminal_unknown'] is False and len(v['counterfactual_scores'])==2 and end['tick']>=tick,'incomplete terminal')
 need(live==([bid] if str(bid) in end['projectiles'] else []) and len(eh)+len(sh)<=1 and not(live and (eh or sh)),'contradictory live/hit')
 for row,victim in [(q,1-s) for q in eh]+[(q,s) for q in sh]:need(row['owner']==s and row['victim']==victim and row['projectile_id']==bid and birth[0]['tick']<=row['tick']<end['tick'],'wrong projectile attribution')
 kind='terminal-truncated-active' if live else 'observed-new-self-hit' if sh else 'resolved-fixed-trace-hit-no-new-self' if eh else 'resolved-fixed-trace-no-hit-no-new-self'
 need(kind==v['classification'],'class mismatch')
 scores=v['counterfactual_scores'];out='win' if scores[s]>scores[1-s] else 'loss' if scores[s]<scores[1-s] else 'draw';return kind,out
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch('[A-Za-z0-9-]{1,50}',m['id']),'foreign parent');paths={}
 for k,item in m['artifacts'].items():
  p=inside(root,item['file']);h=H(p.read_bytes());need(h==item['sha256'] and (k not in EXPECTED or h==EXPECTED[k]),'foreign or damaged bytes: '+k);paths[k]=p
 need(set(paths)==set(EXPECTED)|{'original_windows','ordinary','window_summary','original_registration','original_maps'},'bad input roles')
 reg=read(paths['registration']);rp=read(paths['report']);roots=jsonl(paths['roots']);lines=jsonl(paths['raw']);obs=jsonl(paths['original_windows']);ordinary=read(paths['ordinary'])
 need(reg['source']==rp['source'] and not reg['source']['dirty'] and len(obs)==96 and reg['games']==71 and reg['invalid_no_tape']==25,'source or denominator')
 for k,name in (('original_windows','funnel_matches_sha'),('ordinary','conclusion_sha'),('window_summary','funnel_report_sha'),('original_maps','maps_sha'),('original_registration','registration_sha')):need(H(paths[k].read_bytes())==reg[name],'ordinary correspondence')
 need([v['root'] for v in lines]==roots and len(lines)==reg['root_count']==rp['roots'] and rp['results_sha']==EXPECTED['raw'] and rp['roots_sha']==EXPECTED['roots'] and rp['registration_sha']==EXPECTED['registration'],'ordered preregistration')
 cases={(z['model'],z['map'],z['seat']):z for z in obs if z['valid']};need(len(cases)==71,'incomplete cases')
 tapes={};seen=set();tags=defaultdict(Counter);counts=Counter();scores=Counter();priorhits=0
 for v in lines:
  r=v['root'];key=(r['model'],r['map'],r['seat']);z=cases[key]
  if key not in tapes:
   tp=inside(root,'r68-ordinary-96/'+key[0]+'.jsonl.tapes/'+key[1]+'-'+str(key[2])+'.json');need(H(tp.read_bytes())==z['tape_sha'],'ordinary tape');tapes[key]=read(tp)
  tick,actions=tapes[key][r['decision_index']];need(tick==r['tick'] and actions[key[2]]==r['original_action'] and r['tape_sha']==z['tape_sha'] and r['model_sha']==z['model_sha'] and r['control_terminal_sha']==z['terminal_sha']==v['control_terminal']['state_sha'] and v['control_terminal']['terminal'] and z['outcome']=='loss','reference identity')
  need(ordinary['models'][key[0]]['source_log_sha']==z['source_log_sha'],'model source')
  tags[key].update(r['tags']);uid=(r['tape_sha'],r['seat'],r['decision_index'],r['root_state_sha'])
  need(v['duplicate_exact_fixed_trace']==(uid in seen),'duplicate miscount');seen.add(uid)
  k,o=validate_row(v);counts[k]+=1;scores[o]+=1
  if v['new_hit_events'] and (not v['counterfactual_first_own_after_root'] or v['new_hit_events'][0]['tick']<v['counterfactual_first_own_after_root'][0]):priorhits+=1
 need(set(tags)==set(cases) and all(c=={'first-battle':1,'closest-pre-own-damage':1,'last-pre-own-damage':1} for c in tags.values()),'anchor coverage')
 need(len(seen)==rp['unique_fixed_traces']==reg['unique_state_tape_roots'] and counts==rp['classes'],'aggregate agreement')
 return dict(schema='katatank-known-fixed-command-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(original_complete=len(cases),original_invalid=25,roots=len(lines),distinct_fixed_traces=len(seen),categories=dict(counts),conditional_terminal_results=dict(scores),hit_before_own_damage_after_root=priorhits),scope='Development-only retrospective fixed commands; never a newly executed opponent, training label, or deployment permission.',may_promote=False,open=[dict(id='REACH_FIRST_SAFE_WINDOW',diagnosis='On these fixed movelists a single extra shot sometimes registers contact but never wins; 18 cause own damage and 49 are still airborne at the terminal.',acceptance='On separately generated course maps learn motion into a certified pre-damage window; compare a standard, responsive original opponent independently. Never feed recorded adversary futures or rollouts of this development roster to the learner.'),dict(id='FIXED_TRACE_NOT_PERMISSION',diagnosis='25 conditional game hits do not certify safety against other continuations.',acceptance='Require a public-state sufficient proof across admissible responses, true native negative controls and time bounds; never treat a live-at-terminal projectile as resolved.')])
