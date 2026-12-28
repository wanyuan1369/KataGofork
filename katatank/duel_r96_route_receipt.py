"""Verified failure of route rank on short-cover own conditional course."""
import gzip,json,collections
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r96-own-route-matched-diagnostic-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R96OwnRouteMatched' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 a,b,c,d,e=map(lambda k:read(f[k]),('summary','registration','report','independent','physical'))
 need(a['source']==b['source']==d['source'] and not a['source']['dirty'] and a['registration_sha']==c['registration_sha']==e['registration_sha']==h('registration') and a['report_sha']==d['report_sha']==h('report') and a['independent_sha']==h('independent') and a['physical_sha']==h('physical') and a['physical_runner_sha']==h('physical_runner'),'frozen evidence links')
 need(a['baby_role']==b['baby_role']=='not_present' and a['weight_updates']==0 and len(b['maps'])==4 and b['budget']==16 and b['depth']==2,'own teacher no training')
 stats=collections.defaultdict(collections.Counter)
 for i in range(4):
  for s in (0,1):
   for arm in ('guide','route'):
    x=next(q for q in d['facts'] if q['map']==b['maps'][i]['map_sha'] and q['seat']==s and q['mode']==arm)
    y=next(q for q in e['facts'] if q['index']==i and q['seat']==s and q['mode']==arm)
    p=f['report'].parent/f'full-{i}-{s}-{arm}';need(H((p/'trace.json.gz').read_bytes())==x['trace_sha'] and H((p/'actual-search.npz').read_bytes())==x['labels_sha'] and bool(x['terminal'])==y['terminal'] and x['points']==y['points'],'complete own teacher tape')
    z=json.loads(gzip.decompress((p/'trace.json.gz').read_bytes()));need(len(z['actual'])==len(z['search'])==y['rows'] and y['actual_timing_over100']==y['rows'] and y['strict_valid'] is False and y['self_hits']==0,'actual offline budget retained')
    k=stats[arm];k['games']+=1;k['roots']+=y['rows'];k['pvt']+=x['td_rows'];k['terminal']+=bool(x['terminal']);k['wins']+=bool(x['terminal'] and x['points'][s]==100);k['losses']+=bool(x['terminal'] and x['points'][s]==0);k['hits']+=x['effective_own_hits'];k['shots']+=y['actual_shots'];k['wall_frames']+=y['wall_frames'];k['pure_active']+=bool(x['pure_active_win'])
 need(len(d['facts'])==len(e['facts'])==16 and d['counts']==a['independent_counts'] and d['counts']['rows']==1105 and d['counts']['td_rows']==925 and d['counts']['censored']==1 and d['counts']['rerun_initial_searches']==d['counts']['rerun_initial_beam']==16,'independent counts')
 need(stats['guide']['roots']==479 and stats['route']['roots']==626 and stats['guide']['wins']==7 and stats['route']['wins']==6 and stats['guide']['terminal']==8 and stats['route']['terminal']==7 and all(x['shots']==x['hits']==9 and x['pure_active']==2 for x in stats.values()),'recorded failure')
 pairs=a['paired'];need(len(pairs)==8 and all(x['same_actual_tape'] for x in pairs if not x['cover']) and sum(x['wall_frames'][0] for x in pairs)==0 and sum(x['wall_frames'][1] for x in pairs)==3 and all(x['first112'][1]>x['first112'][0] for x in pairs if x['cover']),'specific short cover did not test wall trap')
 return dict(schema='katatank-r96-own-route-matched-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(arms={k:dict(v) for k,v in stats.items()},independent=d['counts'],nine_matched_hits_each=True,all_1105_over100=True,pairs=pairs,origin=dict(baby_role='not_present',baby_action_labels=False,weight_updates=0)),scope='Actual originally registered own opponent only, 180 root cap. One nonterminal route trace is policy-only, never fictitious terminal TD. Old guide zero wall frames on short cover: no causal evidence against long-wall escape generally. Failed candidate not promoted.',may_promote=False,open=[dict(id='WALL_ROUTE_BEFORE_FIRST_WINDOW',diagnosis='R96 route failed short-cover causal contrast. Old wall projections zero, route three; four covered pairs first112 delayed, no added active hits and one censored path. Open controls identical. Therefore short fixtures failed to test long-wall problem as well as no observed strength gain.',acceptance='Separate new long-wall pressure test must actually reproduce old projection stall, then evaluate same fixed original search budget after physical improvement; no TD on censored rows, no Baby behavior labels or safety relaxation.')])
