"""Extract exact scoped V3 opportunity counts from an independently replayed
native-tape funnel. Never turn a lack of proof into proof a shot was impossible.
"""
import collections,json,math,re
from pathlib import Path
from katatank.duel_course_review import H,read,need,inside
from katatank.contract import BATTLE_ACTIONS
SCHEMA='katatank-prior-to-damage-native-window-v1'
def run(root,manifest,parent):
 m=read(manifest);need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch(r'[A-Za-z0-9-]{1,50}',m['id']),'basis');files={}
 for k,v in m['artifacts'].items():
  f=inside(root,v['file']);need(H(f.read_bytes())==v['sha256'],'changed '+k);files[k]=f
 report=read(files['report']);j=read(files['registration']);ordinary=read(files['ordinary']);need(not report['source']['dirty'] and report['rows_sha']==H(files['matches'].read_bytes()) and report['windows_sha']==H(files['windows'].read_bytes()) and report['registration_sha']==H(files['registration'].read_bytes()) and report['conclusion_sha']==H(files['ordinary'].read_bytes()),'misbound reports')
 rr=[json.loads(x) for x in files['matches'].read_bytes().splitlines()];ws=[json.loads(x) for x in files['windows'].read_bytes().splitlines()];cases={};windows=collections.defaultdict(list);obs=collections.Counter();valid=0;no=0
 need(set(files)=={'matches','windows','report','registration','ordinary'}|set(j['models']),'unexpected roles')
 for arm in j['models']:
  f=files[arm];rows=[json.loads(x) for x in f.read_bytes().splitlines()];need(len(rows)==16 and ordinary['models'][arm]['source_log_sha']==H(f.read_bytes()),'bad ordinary suite')
  for x in rows:cases[arm,x['map_sha256'],x['seat']]=x
 need(len(cases)==96==len(rr) and set(cases)=={(v['model'],v['map'],v['seat']) for v in rr},'coverage');wk=set()
 for w in ws:
  key=(w['model'],w['map'],w['seat']);kw=(*key,w['tick']);need(key in cases and kw not in wk and w['legal_fire_ids'],'window identity');wk.add(kw);windows[key].append(w)
 for v in rr:
  arm=v['model'];key=(arm,v['map'],v['seat']);w=windows[key];r=cases[key];ok=r['outcome']!='invalid';need(v['valid']==ok and v['outcome']==r['outcome'] and v['model_sha']==r['model_sha256'] and v['source_log_sha']==H(files[arm].read_bytes()),'row mismatch')
  if not ok:
   need(not w and not v['counts'] and v['invalid']==r['invalid'],'invalid inferred');continue
  valid+=1;c=v['counts'];tp=Path(str(files[arm])+'.tapes')/(v['map']+'-'+str(v['seat'])+'.json');need(H(tp.read_bytes())==r['tape_file_sha256']==v['tape_sha'] and v['terminal_sha']==r['terminal_state_sha256'],'terminal/trace')
  tape=dict(json.loads(tp.read_bytes()));need(c['decisions']==len(tape) and c['battle_decisions']==sum(t>=60 for t in tape) and c['eligible']==len(w),'bad count')
  for name,flag in [('own','before_own_damage'),('either','before_either_damage')]:
   need(c['eligible_before_'+name]==sum(z[flag] for z in w) and c['battle_before_'+name]+c['battle_after_'+name]==c['battle_decisions'],'timing')
  for z in w:
   a=tape[z['tick']][v['seat']];i=7+BATTLE_ACTIONS.index((a['move'],a['turn'],a['fire']));need(i==z['recorded_action'] and z['requested']==a['fire'] and all(BATTLE_ACTIONS[k-7][2] for k in z['legal_fire_ids']) and ((not z['requested']) or i in z['legal_fire_ids']),'actual action binding')
   need(math.isclose(z['best_hold']-z['best_fire'],z['hold_minus_fire'],abs_tol=1e-7) and 0<=z['fire_mass']<=1 and sum(k['emitted'] for k in z['clock'])==z['emitted'],'physics/readout')
  need(c['requests']==sum(z['requested'] for z in w)==sum(bool(a[v['seat']].get('fire')) for a in tape.values()) and c['declined']==sum(not z['requested'] for z in w),'request mismatch')
  obs.update(c);no+=not w
 overall=report['overall'];z=overall['counts'];need(overall['valid']==valid and overall['invalid']==96-valid and z['no_window_games']==no and all(z[k]==n for k,n in obs.items()),'aggregate mismatch')
 return dict(schema='katatank-standard-fire-window-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(valid=valid,invalid=96-valid,battle_decisions=obs['battle_decisions'],pre_first_damage_decisions=obs['battle_before_own'],pre_first_damage_windows=obs['eligible_before_own'],certified_windows=obs['eligible'],never_window_games=no,declined=obs['declined'],requests=obs['requests'],true_shots=obs['emitted'],hits=obs['hits'],self_hits=obs['self_hits']),scope='exact public locked-flight V3 opportunities on complete known original native replays only',open=[dict(id='REACH_FIRST_SAFE_WINDOW',diagnosis='Across the complete standard tapes the current public shield allowed no fire window before taking damage. This diagnoses the reached states and current sufficient certificate jointly; not all possible paths or the engine legal action space.',acceptance='Use original pre-damage controls and public-safe action histories to distinguish moving to a certificate from an unnecessarily narrow certificate; validate real causal evidence, then compare all paired native original starts without opponent fallback, self-hits or deadlines.')],may_promote=False)
