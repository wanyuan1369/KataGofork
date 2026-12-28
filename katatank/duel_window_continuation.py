"""Turn audited retrospective diagnostics into a specific read-only next action.
No classifier here can approve a model, remove a required issue or execute code.
"""
import collections,hashlib,json,math
from pathlib import Path
from katatank.duel_development_roster import require,SCOPE
from katatank.duel_learning_binding import ARCHIVE_SHA
MODES=('root-only','root-plus-own')
WINDOWS=('c7131f268e335cee23795acd7122d736c5d757d72f9c078f2ffae46b05b06cfe','6b72a5e276a663fed1a128af18b5511fa24cd22fbf86298bf83a24c4238619f1')
PRESSURE=('03204fa1ee72ccb2e85a3470b095dfd8bc234940c1a40604f3c5379fa48753cf','ba4bae0b46f71349b5116435cccc2466e1ef744c9c53a43f2435db43fb9b8d54')
DIST='f673b2aa2cbaaa50c6ab1c9a16809415078f6a6313fb86df19f39a9115870839'
def forecast(games,before,states,windows,hits):
 if not (0<games and all(isinstance(x,int) and x>=0 for x in (games,before,states,windows,hits)) and before<=games and windows<=states):raise ValueError('invalid diagnosis denominator')
 if before==games and states and not windows and not hits:return 'CREATE_BEFORE_DAMAGE_WINDOW'
 if windows and not hits:return 'INSPECT_EXISTING_WINDOWS'
 return 'MORE_EVIDENCE'
def derive(root,manifest):
 root=Path(root).resolve()
 def read(name,expected,lines=False):
  p=(root/name).resolve()
  if root not in p.parents:raise ValueError('input outside private experiment root')
  b=p.read_bytes()
  if hashlib.sha256(b).hexdigest()!=expected:raise ValueError('unverified diagnostic source: '+name)
  return [json.loads(x) for x in b.splitlines() if x] if lines else json.loads(b)
 m=manifest
 if m.get('round_id')!='S7Q4' or m.get('issue')!='NN_ONLY_FIRE' or m.get('scope')!=SCOPE or m.get('archive_ingest') is not True or m.get('new_games')!=0:raise ValueError('different analysis scope')
 distances=read('approach-diverse-native-distance.json',DIST)['results'];out={}
 keys=lambda row:(row['map'],row['seat'])
 for i,(arm,mode) in enumerate(zip(('baseline','candidate'),MODES)):
  pin=m['files']['archive_original_'+arm];prefix='approach-diverse-native-'+mode
  if pin['sha256']!=ARCHIVE_SHA[mode] or pin['file']!=prefix+'.jsonl':raise ValueError('archive not bound')
  rows=read(pin['file'],pin['sha256'],True);require(SCOPE,[(z['map_sha256'],z['setup_sha256'],z['seed'],z['seat']) for z in rows])
  valid={(z['map_sha256'],z['seat']) for z in rows if z['outcome']!='invalid'}
  pr=read(prefix+'-pressure.json',PRESSURE[i])
  if pr['source_result_sha256']!=pin['sha256']:raise ValueError('pressure linked to wrong game')
  pres={keys(z):z for z in pr['details'] if z.get('outcome')!='invalid'};dists={keys(z):z for z in distances[mode]['rows']};ww=read('approach-diverse-window-'+mode+'.json',WINDOWS[i]);wr={keys(z):z for z in ww['facts']}
  if not all(set(z)==valid for z in (wr,pres,dists)):raise ValueError('incomplete matched valid games')
  before=states=allowed=hits=0;reject=collections.Counter()
  for k in sorted(valid):
   record,wait,ds=wr[k],pres[k],dists[k];edge=record['first_enemy_hit_tick']
   if edge!=min(z['tick'] for z in wait['received']):raise ValueError('first incoming time mismatch')
   before+=int(ds['min_before_first_hp_loss']<=175)
   hits+=len(wait['inflicted']);ticks=set()
   for row in record['decisions']:
    t=row['tick']
    if t in ticks or t>edge or not 0<=row['distance']<=175 or not math.isfinite(row['heading_error']):raise ValueError('not a unique pre-injury in-range decision')
    ticks.add(t);states+=1;allowed+=int(row['eligible']>0)
    if sorted(x[0] for x in row['denials'])!=list(range(8,37,2)):raise ValueError('missing legal action candidate')
    for j,why in row['denials']:
     if why:reject.update(why)
   if len(ticks)!=record['counts']['states']:raise ValueError('wrong constituent denominator')
  if (states,allowed)!=(ww['total']['states'],ww['total']['states_with_window']):raise ValueError('inconsistent aggregate')
  out[mode]=dict(games=len(valid),reached_before_damage=before,near_decisions=states,fire_candidates=states*15,states_with_certified_fire=allowed,actual_enemy_hits=hits,task=forecast(len(valid),before,states,allowed,hits),nonexclusive_reasons=dict(reject))
 direction='Train relative movement with a moving independent in-game actor and verify that a physically certified opportunity is created before initial HP loss. Compare full original-start paired games and actual first hit; mere distance or static target hits are not success.' if all(v['task']=='CREATE_BEFORE_DAMAGE_WINDOW' for v in out.values()) else 'Inspect verified mode-specific evidence before choosing another repair.'
 return dict(schema='katatank-window-continuation-v1',scope='registered original-start development; retrospective only',new_games=0,may_promote=False,arms=out,addresses=['NN_ONLY_FIRE','NO_WINDOW','NATIVE_WINS'],next_action=direction,witness_note='Overlapping reasons are failures of sufficient certificates, never proof that an off-mask shot would miss.')
