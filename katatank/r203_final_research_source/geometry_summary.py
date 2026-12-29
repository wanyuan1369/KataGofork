"""Post-course root-weighted geometry/motion associations, not a causal model or new simulation."""
import collections,hashlib,json,math,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
need=lambda x,m: None if x else (_ for _ in ()).throw(ValueError(m))
def median(v): return None if not v else statistics.median(v)
def mean(v): return None if not v else statistics.fmean(v)
def wrap(x):return abs(math.atan2(math.sin(x),math.cos(x)))
def bins(r):
 d=r['distance'];return '<32' if d<32 else '32–56' if d<=56 else '56–80' if d<=80 else '80–112' if d<=112 else '>112'
def valid(r):
 m=r['motion'];need(m['frames']>0 and m['frames']<=4,'actual frame count');own=r['own_position'];enemy=r['enemy_position'];dx=enemy[0]-own[0];dy=enemy[1]-own[1];need(abs(math.hypot(dx,dy)-r['distance'])<1e-8 and abs(m['initial_distance']-r['distance'])<1e-8,'real relative geometry');ang=math.atan2(dy,dx)
 return dict(distance=r['distance'],heading_error=wrap(ang-r['own_angle']),enemy_heading_error=wrap(ang+math.pi-r['enemy_angle']),own_path_speed=60*m['own_path']/m['frames'],enemy_path_speed=60*m['enemy_path']/m['frames'],relative_radial_closing_speed=60*(m['initial_distance']-m['final_distance'])/m['frames'],own_radial_contribution=60*m['own_closing_contribution']/m['frames'],enemy_radial_contribution=60*m['enemy_closing_contribution']/m['frames'])
def stat(rr):
 z=[valid(r)for r in rr];d=collections.defaultdict(lambda:[0,0]);
 for r in rr:
  q=d[bins(r)];q[0]+=1;q[1]+=r['legal_fire']>0
 return dict(battle_roots=len(rr),unique_games=len({r['game']for r in rr}),legal_windows=sum(r['legal_fire']>0 for r in rr),actual_hits=sum(r['actual_hit_count']for r in rr),actual_strict_birth_and_hit=sum(r['actual_hit_count']for r in rr if r['strict_preinjury']),distance_bin_root_count_and_legal={k:v for k,v in d.items()},near112_roots=sum(r['distance']<=112 for r in rr),near112_legal=sum(r['distance']<=112 and r['legal_fire']>0 for r in rr),metrics={k:dict(mean=mean([a[k]for a in z]),median=median([a[k]for a in z])) for k in (z[0] if z else [])})
def main():
 r=P/'actual/rows.jsonl';need(H(r)=='db0d612f5835ffdbd0277207bf0974989ea7e1ab626c595fbf2cf407e6f127e9','raw rows digest');all=[json.loads(l)for l in r.read_text().splitlines()];need(len(all)==len({a['row_id']for a in all})==4745,'actual row scope');g=json.loads((P/'actual/report.json').read_bytes());need(H(P/'actual/report.json')=='044d9144282a59226d6ded528c04b3e51ad7bc2abfc7d40365390d21be396666' and len(g['games'])==48 and len(g['pairs'])==24,'actual verified report');rows=[a for a in all if not a['prep']];need(len(rows)==4025,'battle root count')
 grouped={};games={};pairs=[]
 for op in ('old','strong'):
  for mode in ('control','guide'):
   sub=[a for a in rows if a['opponent']==op and a['mode']==mode];key=mode+'-'+op;gg=[a for a in g['games']if a['key']['opponent']==op and a['key']['mode']==mode];need(len(gg)==12,'12 matched games');
   grouped[key]=dict(all=stat(sub),prior_injury=stat([a for a in sub if a['strict_preinjury']]),no_legal=stat([a for a in sub if not a['legal_fire']]),legal=stat([a for a in sub if a['legal_fire']>0]),clean_active_wins=sum(x['clean_active']for x in gg),first_injury_game_count=sum(x['first_injury_tick']is not None for x in gg),first_injury_tick_median_among_injured=median([x['first_injury_tick']for x in gg if x['first_injury_tick']is not None]));
 for a in g['games']:
  key=a['key']['key'];sub=[r for r in rows if r['game']==key];games[key]=dict(key=key,layout=a['key']['index'],hero=a['key']['hero'],opponent=a['key']['opponent'],mode=a['key']['mode'],clean_active=a['clean_active'],first_injury_tick=a['first_injury_tick'],all=stat(sub),preinjury=stat([r for r in sub if r['strict_preinjury']]))
 for a in g['pairs']:
  c=games[a['control']];q=games[a['guide']];need(c['layout']==q['layout'] and c['hero']==q['hero'] and c['opponent']==q['opponent'],'fixed matched scope');d=a['first_action_divergence_tick'];same=[r for r in all if r['game'] in (a['control'],a['guide']) and r['tick']==d];need(len(same)==2 and same[0]['before_sha']==same[1]['before_sha'],'first action divergence exact same root');same.sort(key=lambda r:r['mode']);pairs.append(dict(layout=c['layout'],hero=c['hero'],opponent=c['opponent'],control=c['key'],guide=q['key'],clean_delta=int(q['clean_active'])-int(c['clean_active']),legal_windows_delta=q['all']['legal_windows']-c['all']['legal_windows'],preinjury_legal_delta=q['preinjury']['legal_windows']-c['preinjury']['legal_windows'],hits_delta=q['all']['actual_hits']-c['all']['actual_hits'],first_action_divergence_tick=d,first_state_divergence_tick=a['first_state_divergence_tick'],same_state_distance=same[0]['distance'],same_state_control_action=same[0]['actual_joint'][c['hero']],same_state_guide_action=same[1]['actual_joint'][c['hero']],same_state_opponent_action_equal=same[0]['actual_joint'][1-c['hero']]==same[1]['actual_joint'][1-c['hero']],control_preinjury=c['preinjury']['metrics'],guide_preinjury=q['preinjury']['metrics']))
 need(len(pairs)==24,'all pair mechanisms');out=dict(schema='R203-physical-geometry-stratification-v1',source_rows_sha=H(r),report_sha=H(P/'actual/report.json'),source_sha=H(Path(__file__)),scope='Actual original C verified historical rows. Velocities from actual path and elapsed physics frames; radial closure from actual terminal and initial distance. Root-weighted associations, not causal across diverged states, no new candidate, mask or simulation. Angles radians, speeds game units per second.',groups=grouped,games=games,pairs=pairs,limitations='Only six authored courses, no wall projection in actual samples; distance, heading, motion associations do not identify which sufficient V3 clause failed without per-candidate proof; no hidden future actions.')
 f=P/'geometry-summary.json';need(not f.exists(),'immutable new evidence');f.write_text(json.dumps(out,indent=2)+'\n');print(H(f),len(rows),len(pairs))
if __name__=='__main__':main()
