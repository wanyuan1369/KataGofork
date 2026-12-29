import json,hashlib,math,statistics,collections
from pathlib import Path
D=Path(__file__).parent;B=D.parent/'r203-full48-fire-diagnosis';H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
g=json.load(open(B/'geometry-summary.json'));r=json.load(open(B/'actual/report.json'));allrows=[json.loads(l) for l in (B/'actual/rows.jsonl').read_text().splitlines()];rows=[x for x in allrows if not x['prep']]
assert H(B/'geometry-summary.json')=='52581bcd914b6602499c18c12c77ed2371fd7460e834925355e95b2fb9b66396' and H(B/'actual/rows.jsonl')==g['source_rows_sha'] and H(B/'geometry_summary.py')==g['source_sha'] and len(allrows)==4745 and len(rows)==4025
bygame=collections.defaultdict(list);derived={};radial_err=0
for x in rows:
 a=x['own_position'];b=x['enemy_position'];dx=b[0]-a[0];dy=b[1]-a[1];dist=math.dist(a,b);m=x['motion'];n=m['frames'];assert 1<=n<=4 and abs(dist-x['distance'])<1e-8 and abs(dist-m['initial_distance'])<1e-8
 assert m['own_wall_projection_frames']==m['enemy_wall_projection_frames']==0
 dt=n/60;theta=math.atan2(dy,dx);out=dict(distance=dist,heading_error=abs(math.remainder(theta-x['own_angle'],math.tau)),enemy_heading_error=abs(math.remainder(theta+math.pi-x['enemy_angle'],math.tau)),own_path_speed=m['own_path']/dt,enemy_path_speed=m['enemy_path']/dt,relative_radial_closing_speed=(dist-m['final_distance'])/dt,own_radial_contribution=m['own_closing_contribution']/dt,enemy_radial_contribution=m['enemy_closing_contribution']/dt)
 radial_err=max(radial_err,abs(out['relative_radial_closing_speed']-out['own_radial_contribution']-out['enemy_radial_contribution']))
 derived[x['row_id']]=out;bygame[x['game']].append(x)
def stats(xs):
 m={}
 if xs:
  for k in derived[xs[0]['row_id']]:
   a=[derived[x['row_id']][k]for x in xs];m[k]={'median':statistics.median(a),'mean':statistics.fmean(a)}
 return dict(roots=len(xs),legal=sum(x['legal_fire']>0 for x in xs),hits=sum(x['actual_hit_count']for x in xs),strict=sum(x['actual_hit_count']for x in xs if x['strict_preinjury']),metrics=m)
def chk(x,y):
 a=stats(x);assert (a['roots'],a['legal'],a['hits'],a['strict'])==(y['battle_roots'],y['legal_windows'],y['actual_hits'],y['actual_strict_birth_and_hit'])
 for k,v in a['metrics'].items():
  for f,n in v.items():assert abs(n-y['metrics'][k][f])<1e-8
 return a
groups={}
for k,q in g['groups'].items():
 mode,opp=k.split('-');sub=[x for x in rows if x['mode']==mode and x['opponent']==opp];gg=[x for x in r['games'] if x['key']['mode']==mode and x['key']['opponent']==opp];first=statistics.median([x['first_injury_tick']for x in gg if x['first_injury_tick'] is not None]);assert first==q['first_injury_tick_median_among_injured']
 groups[k]=dict(all=chk(sub,q['all']),pre=chk([x for x in sub if x['strict_preinjury']],q['prior_injury']),no_legal=chk([x for x in sub if not x['legal_fire']],q['no_legal']),legal=chk([x for x in sub if x['legal_fire']],q['legal']),first_injury_median=first)
for name,q in g['games'].items():
 chk(bygame[name],q['all']);chk([x for x in bygame[name] if x['strict_preinjury']],q['preinjury'])
pairs=[]
whole=collections.defaultdict(dict)
for x in allrows:whole[x['game']][x['tick']]=x
for pair in g['pairs']:
 a,b=whole[pair['control']],whole[pair['guide']];ts=sorted(a.keys()&b.keys());first=next(t for t in ts if a[t]['actual_joint']!=b[t]['actual_joint']);u,v=a[first],b[first];h=pair['hero']
 assert first==pair['first_action_divergence_tick'] and u['before_sha']==v['before_sha'] and u['actual_joint'][h]!=v['actual_joint'][h] and u['actual_joint'][1-h]==v['actual_joint'][1-h] and pair['same_state_opponent_action_equal'] and u['fire_visits']==v['fire_visits']==u['legal_fire']==v['legal_fire']==0
 same=[t for t in ts if a[t]['before_sha']==b[t]['before_sha']];assert all(a[t]['fire_visits']==b[t]['fire_visits'] and a[t]['legal_fire']==b[t]['legal_fire'] for t in same)
 for k,field in [('legal','legal_windows_delta'),('hits','hits_delta')]:assert stats(bygame[pair['guide']])[k]-stats(bygame[pair['control']])[k]==pair[field]
 pairs.append(dict(layout=pair['layout'],hero=h,opponent=pair['opponent'],first=first,common_state=len(same),opponent_equal=True,no_fire_visit_diff=True))
assert len(pairs)==24
out=dict(geometry_sha=H(B/'geometry-summary.json'),source_rows_sha=H(B/'actual/rows.jsonl'),battle_rows=len(rows),groups=groups,pairs=pairs,radial_contribution_identity_max_error=radial_err,wall_projection_frames=0,scope='Read-only independent recalculation from prior actual original-C verified rows; no new physical replay, association after action divergence not causal; reported zero wall projection specific to courses.')
(D/'report.json').write_text(json.dumps(out,indent=2)+'\n');print('PASS',len(rows),len(pairs),'radial contribution residual',radial_err)
