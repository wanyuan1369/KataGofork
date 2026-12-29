"""Two-audit exact historical training-source attack scarcity, no held or new games."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r201-actual-training-attack-coverage-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R201ActualTrainingAttackCoverage' and m['parent_receipt_sha256']==parent,'basis')
 f=verify_files(root,m);h=lambda k:H(f[k].read_bytes());q=read(f['report']);i=read(f['independent']);a=read(f['conclusions']);F=read(f['fire_rows']);B=read(f['births']);rows=[json.loads(x)for x in f['rows'].read_bytes().splitlines()]
 need(i['independent_pass'] is True and i['original_c_sha']=='8aec1f3d28cf2a123e7eed224cb9555178bba1250bb5078435d832e46341f891' and i['sources']['report.json']==a['report_sha']==h('report') and i['sources']['audit.py']==q['source_script_sha']==h('audit') and i['sources']['rows.jsonl']==q['rows_sha']==a['rows_sha']==h('rows') and i['sources']['fire_visit_rows.json']==q['fire_rows_sha']==a['fire_row_sha']==h('fire_rows') and i['sources']['projectile_births.json']==q['births_sha']==h('births') and i['sources']['conclusions.json']==h('conclusions'),'actual full source audit with independent physical verification')
 ref={}
 for g in (0,1):
  gm=read(f[f'g{g}_manifest']);rev=read(f[f'g{g}_audit']);need(h(f'g{g}_manifest')==i['generation_manifests'][str(g)]==rev['manifest_sha'] and h(f'g{g}_audit')==i['generation_independent'][str(g)] and rev['independent_pass'] is True,'actual independently reviewed original natural generation')
  for x in gm['games']:ref[x['game_key']]=x
 need(len(ref)==len(i['games'])==24 and sum(x['rows']for x in ref.values())==10024 and sum(x['frames']for x in i['games'])==i['frames']==26633 and all(x['receipt_sha']==ref[x['key']]['receipt_sha'] and x['rows']==ref[x['key']]['rows']for x in i['games']),'all original24 natural source rows/physical frames')
 need(len(rows)==len({x['row_id']for x in rows})==10024 and F==[x for x in rows if x['fire_visits']>0] and len(F)==36,'all unique actual owned rows and real fire subset')
 C=collections.Counter();games=collections.Counter();pairs=collections.defaultdict(dict);fit={}
 for x in rows:
  key=x['game'];games[key]+=1
  need(key in ref and x['kind']in ('raw','self') and x['terminal_outcome']in ('W','L') and x['terminal_wl']==(1. if x['terminal_outcome']=='W' else -1.) and type(x['fire_visits'])is int and 0<=x['fire_visits']<=x['budget'] and type(x['legal_fire'])is int and x['legal_fire']>=0 and (x['legal_fire']>0 or not(x['fire_visits'] or x['sampled_fire'])),'actual owned terminal/legal provenance')
  need(all(math.isfinite(x[k])for k in ('root_wl','raw_wl','fire_target_mass')),'finite actual predictions')
  C.update(rows=1,win=int(x['terminal_outcome']=='W'),loss=int(x['terminal_outcome']=='L'),battle=int(not x['prep']),no_legal=int(not x['prep'] and not x['legal_fire']),legal_fire_rows=int(x['legal_fire']>0),fire_visit_rows=int(x['fire_visits']>0),fire_visits=x['fire_visits'],sampled_fire=int(x['sampled_fire']),raw_positive=int(x['raw_wl']>0),search_positive=int(x['root_wl']>0),raw_positive_on_actual_loss=int(x['terminal_outcome']=='L' and x['raw_wl']>0),search_positive_on_actual_loss=int(x['terminal_outcome']=='L' and x['root_wl']>0))
  if x['sampled_fire'] and not x['emissions']:C['cooldown_no_emission']+=1
  if x['kind']=='self':pairs[(key,x['tick'])][x['seat']]=x
  for em in x['emissions']:
   C.update(owned_emitted=1,owned_hit=int(em['hit_enemy']),owned_self=int(em['hit_self']),same_birth_frame=int(em['event'] is not None and em['tick']==em['event']['tick']),no_bounce=int(em['event'] is not None and em['event']['bounces_before_damage']==0))
   if em['hit_enemy']:C['hit_phase_'+x['injury_phase']]+=1
 need(games=={k:v['rows']for k,v in ref.items()} and all(C[k]==i['counters'][k]for k in i['counters']) and C['win']==3500 and C['loss']==6524 and C['battle']==9544 and C['no_legal']==9473 and len(B)==67,'exact real source/visit/shot facts; cooldown not inferred from labels but separately verified')
 W=[x for x in F if x['terminal_outcome']=='W' and x['terminal_cause']=='pure_active'];need(len(W)==22 and len({x['game']for x in W})==3 and len({x['game']for x in F})==5 and sum(x['kind']=='raw' for x in W)==8 and len({x['game']for x in W if x['kind']=='raw'})==1,'true positive pure-active fire label support')
 need(len(pairs)==3353 and all(set(v)=={0,1}for v in pairs.values()),'exact true simultaneous self pairs')
 pv=i['paired_value'];need(sum(all(x['raw_wl']>0 for x in v.values())for v in pairs.values())==pv['both_raw_positive']==3353 and sum(all(x['root_wl']>0 for x in v.values())for v in pairs.values())==pv['both_search_positive']==3343 and abs(sum(sum(x['raw_wl']for x in v.values())for v in pairs.values())/len(pairs)-pv['mean_pair_sum_raw_wl'])<1e-10 and C['raw_positive_on_actual_loss']==pv['raw_positive_on_actual_loss'] and C['search_positive_on_actual_loss']==pv['search_positive_on_actual_loss'],'actual same-state mutually positive leaf estimates, not a sign bug claim')
 for arm in ('P1','P2','P2R'):
  z=collections.Counter()
  for x in F:
   n=x['written_and_selected'][arm]['selected'];pure=x['terminal_outcome']=='W' and x['terminal_cause']=='pure_active'
   z.update(fire_rows=n,pure_W=n*int(pure),pure_W_strict_pre=n*int(pure and x['injury_phase']=='strict_pre'),raw_rows=n*int(x['kind']=='raw'),raw_pure_W=n*int(x['kind']=='raw' and pure),hits=n*sum(e['hit_enemy']for e in x['emissions']))
  d=i['fit'][arm]['selected'];need(all(d[k]==z[k]for k in z) and d==a['fit_fire_exposure'][arm]['selected'],'actual selected exposures, not all candidate labels')
  fit[arm]=dict(z)
 need(a['proposal']['status']=='idea_only_not_registered_not_executed','proposal not executed in this source audit')
 return dict(schema='katatank-r201-actual-training-attack-coverage-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(original_natural_games=24,original_physical_frames=26633,row_counts=dict(C),fire_positive_clean_rows=22,fire_distinct_games=5,raw_positive_clean_distinct_games=1,actual_fit_selection=fit,paired_value=pv),scope='Actual original C replay of both historical natural training generations, all reviewed rows/masks/true outcomes, emission/hit ID/cooldown, original PVT and actual learner exposure counts. Independent second observer confirms all actual row identities/physical evidence; certificate enumeration not repeated independently. No held evaluation maps/tapes, no new match or training, proposal only. Source scarcity upstream of writer, not proof optimizer bug.',may_promote=False,open=[dict(id='ORIGINAL_LIVE_GENERATION_LEARNING',diagnosis='9544 actual battle rows, 9473 no legal fire; 36 true fire-visit rows 94 votes in 5 natural games, 22 positive clean in 3 games, true strong raw positive clean from just 1. Actual P1/P2/P2R selected fire rows11/3/3. All 6524 actual loss rows raw WL positive, search positive6499; both seats same self root often positive. Effective source scarcity real, calibration requires separate actual evaluation, do not guess cause or repeat labels.',acceptance='After independent actual value audit, pre-register 6 new own course layouts×both×two legitimate responsive own opponents×guide/control=48 complete natural. Same actual cap/search/actions/legal hard V3; guide soft prior only, genuine visits and alternatives. Fixed net active additional across layouts/strong row/writer selection/preinjury real hit/no self injury gates; all48/failures/timeouts preserved. Only if independently verified actual selected useful source density, fit original mechanism; separate fresh strict ordinary, no held tuning or Baby copy.')])
