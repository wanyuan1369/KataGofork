"""Read-only evidence-to-task adapter for a frozen offline game counterfactual.
Does not execute or train a bot, classify unknowns as safe, or authorize actions.
Never put these evaluation maps/observed opponent futures into training inputs.
"""
from collections import Counter
from pathlib import Path
import hashlib,json,re,statistics
from katatank.duel_development_roster import require as roster
def H(b):return hashlib.sha256(b).hexdigest()
def need(v,msg):
 if not v:raise ValueError(msg)
PARENT='557eedf5e6eaf56dde18b19591613d39dd211f557a6c21baf3d0a1f1370e64aa'
ARCHIVED='9375ca6183444970a2faedcf6e08831bccc72eb76fdde50a18c666b6c09a46a8'
REPORT='9d00cc289f3cb1cdba81160bfcfe09bede05d5eccdf9520c3f0e2e1b4e70536f'
def bucket(z,seat):
 saved=z['original_action'];changed=z['one_bit_counterfactual']
 need(saved.get('fire') is False and changed==dict(saved,fire=True) and z['matched_motion'] and not z['certified_before'],'permission/other steering changed')
 ids=z['actual_new_projectile_ids'];need(isinstance(ids,list) and len(ids)==1,'cannot isolate a single added game piece')
 h=z['added_enemy_hit_events'];s=z['added_self_hit_events'];need(all(e['owner']==seat and e['victim']==1-seat and e['projectile_id'] in ids for e in h) and all(e['owner']==e['victim']==seat and e['projectile_id'] in ids for e in s),'event attribution mismatch')
 # A single toy projectile is destroyed by first contact; never treat a
 # still-live object at terminal as a safe miss. Boss wins are not derived.
 need(len(h)+len(s)<=1,'inconsistent terminal contact');live=z['active_new_projectile_at_end']
 if live:
  need(not (h or s) and z['end_reason']!='tracked-projectile-resolved','live/resolved conflict')
  return 'unresolved'
 need(z['end_reason']=='tracked-projectile-resolved','unknown truncation');return 'self_hit' if s else 'conditional_hit' if h else 'resolved_miss'
def action_items(c):
 return [v for x,v in [(c['conditional_hit']>0,dict(id='PUBLIC_PROOF_GAP',module='public-only game safety certificate',accept='Compare existing admissible profiles against the observed missed opportunities, keep strict proofs under all legal replies, and validate novel controls on disjoint geometry; fixed-tape hits alone must not authorize fire.')),(c['self_hit']>0,dict(id='PRESERVE_REJECTION',module='toy-referee self-hit regression controls',accept='Do not blindly relax the mask. Reproduce witnessed unsafe events and keep them disallowed unless future motion is explicitly constrained by an independently verified public proof.')),(c['unresolved']>0,dict(id='UNRESOLVED_IS_UNKNOWN',module='teacher data provenance',accept='Do not label live-at-terminal pieces as safe/unsafe without full evidence. Do not train from this known development set or fixed opponent futures.'))] if x]
def derive(root,parent):
 root=Path(root);need(parent==PARENT,'only the reviewed archived queue is in scope')
 src=root/'approach-diverse-native-root-plus-own.jsonl';rb=src.read_bytes();need(H(rb)==ARCHIVED,'not the archived development arm')
 rows=[json.loads(line) for line in rb.splitlines()];keys=[(x['map_sha256'],x['setup_sha256'],x['seed'],x['seat']) for x in rows];need(roster('Baby-native-development',keys)['registered_original_starts'],'roster');inputs={(r['map_sha256'],r['seat']):r for r in rows}
 path=root/'counterfire-root-own/report.json';data=path.read_bytes();need(H(data)==REPORT,'counterfactual report hash');rep=json.loads(data);need(rep['original_log_sha256']==ARCHIVED and len(rep['details'])==len(rep['files'])==16 and not rep['source']['dirty'],'source/folder count')
 c=Counter();initial=Counter();near=Counter();hs=[];done=set();samples=set()
 for g in rep['details']:
  m=g['map'];s=g['seat'];key=(m,s);need(key in inputs and key not in done,'repeated or foreign map/seat');done.add(key)
  name=m+'-'+str(s)+'.json';raw=(path.parent/name).read_bytes();need(H(raw)==rep['files'][name] and g==json.loads(raw),'per-game bytes')
  orig=inputs[key];tape=(root/(src.name+'.tapes')/name).read_bytes();need(H(tape)==g['baseline_tape_sha256']==orig['tape_file_sha256'] and orig['outcome']==g['actual_outcome'] and orig['native_fallback_frames']==0,'source trajectory')
  tp=json.loads(tape);acts=tp['tape'] if isinstance(tp,dict) and 'tape' in tp else tp
  if isinstance(acts,dict):acts=acts['trajectory']
  hh=hashlib.sha256()
  for tick,actions in acts:hh.update(json.dumps(actions,sort_keys=True,separators=(',',':')).encode()+b'\n')
  need(hh.hexdigest()==orig['trace_sha256'],'original actions digest');acts=dict(acts)
  for z in g['samples']:
   k=(m,s,z['tick']);need(k not in samples and re.fullmatch('[a-f0-9]{64}',z['public_obs_sha256']),'duplicate state');samples.add(k)
   need(acts[z['tick']][s]==z['original_action'] and z['actual_control_terminal']['terminal'] and z['actual_control_terminal']['tick']==orig['tick'],'wrong baseline action/terminal')
   cl=bucket(z,s);c[cl]+=1
   if z['tick']==60:initial[cl]+=1
   else:near[cl]+=1;hs.append(abs(z['heading_error']))
 need(len(done)==16 and len(samples)==rep['samples'] and len(initial) and hs,'incomplete sample')
 ap=root/'counterfire-accepted/accepted.json';pp=root/'counterfire-public-cert-audit.json';rows=root/'counterfire-accepted/public-state-rows.jsonl'
 a0,p0,rb=ap.read_bytes(),pp.read_bytes(),rows.read_bytes()
 need(H(a0)=='d6292635c4c0b18f18c65ca6fd1d6fdaa2023e62e1e441c2d99c7250bb6b0dbc' and H(p0)=='c552f86c87cd712bffcb16a21bc28b6e296f6e5aad6bf021f92d4dbdbe97b590','unverified certificate audit')
 aa,pa=json.loads(a0),json.loads(p0);need(H(rb)==aa['state_rows_sha256']==pa['states_sha256'] and H(a0)==pa['accepted_sha256'] and aa['original_report_sha256']==REPORT and aa['roster']['registered_original_starts'],'incompatible public inputs')
 public=[json.loads(v) for v in rb.splitlines()];tested=pa['details'];need([v['row_sha256'] for v in public]==aa['row_sha256']==[v['row_sha256'] for v in tested] and len(tested)==len(samples),'missing state coverage')
 profiles=['instant-contact-2p-v1','forward-contact-2p-v2','locked-flight-2p-v3','locked-box-2p-v4'];reasons=Counter()
 for z,raw in zip(tested,public):
  need((z['map'],z['seat'],z['tick']) in samples and z['candidate_action']==raw['candidate_action'] and set(z['chosen_action_certified'])==set(z['all_existing_certified_fire_ids'])==set(profiles),'certificate key mismatch')
  if z['class_name']=='rejected-resolved-fixed-trace-hit-no-self':reasons[z['short_explanation']['reason']]+=1
 tested_counts={v:sum(bool(z['chosen_action_certified'][v]) for z in tested) for v in profiles}
 any_counts={v:sum(bool(z['all_existing_certified_fire_ids'][v]) for z in tested) for v in profiles}
 need(tested_counts==pa['counts'] and any_counts==pa['any_fire_counts'],'incorrect certificate count')
 return dict(schema='katatank-verified-ordinary-counterfactual-continuation-v1',source=rep['source']['commit'],raw_report_sha256=REPORT,raw_log_sha256=ARCHIVED,ordinary_games_replayed=len(done),new_games=0,new_optimizer_steps=0,rows=len(samples),counts=dict(c),existing_public_profiles=dict(chosen=tested_counts,any_fire=any_counts,conditional_hit_rejections=dict(reasons),diagnostic_only=True),initial=dict(initial),noninitial=dict(near),median_noninitial_heading_error_rad=statistics.median(hs),noninitial_with_abs_bearing_at_most_half_rad=sum(v<=.5 for v in hs),next=action_items(c),status='diagnostic only; never policy inputs, win proof, independent heldout results, or new training labels')
