"""Independent actual virtual-game natural terminal reason and owner analysis."""
import gzip,json,tempfile,sys
from pathlib import Path
from katatank.duel_r75_guide import *
d=Path(sys.argv[1]);reg=read(d/'registration.json');assert reg['source']==identity();facts=[]
with tempfile.TemporaryDirectory() as tmp:
 orc=Oracle(tmp)
 for r in reg['maps']:
  for seat in (0,1):
   for mode in MODES:
    p=d/f"full-{r['index']}-{seat}-{mode}";st=read(p/'report.json');assert st['trace_sha']==sha(p/'trace.json.gz')
    z=json.loads(gzip.decompress((p/'trace.json.gz').read_bytes()));a=initial(r)
    for _ in range(15):a.advance([{},{}])
    start=[int(a.match.S.tanks[s].hp) for s in (0,1)];events=[]
    for x in z['actual']:
     assert x['actual_joint'][1-seat]==rival(*a.observation(1-seat)) and x['actual_joint'][seat]==ACTIONS[x['chosen']] and encode(a,seat)[2][x['chosen']]
     ev=orc.step(a,x['actual_joint']);assert ev==x['events'] and native(a)==x['after_state_sha'];events.extend(ev)
    pts,_=a.scores();end=[int(a.match.S.tanks[s].hp) for s in (0,1)];storm=[int(a.match.S.stormHits[s]) for s in (0,1)]
    assert a.terminal and native(a)==st['end_sha'] and [pts[s] for s in (0,1)]==st['points']
    own_enemy=[x for x in events if x['owner']==seat and x['victim']==1-seat]
    effective=[x for x in own_enemy if x['hp_before_damage']>0]
    enemy_self=[x for x in events if x['owner']==x['victim']==1-seat]
    own_self=[x for x in events if x['owner']==x['victim']==seat]
    win=pts[seat]==100
    pure=win and start[1-seat]>0 and end[1-seat]<=0 and len(effective)>=start[1-seat] and not enemy_self and storm[1-seat]==0
    facts.append(dict(map=r['map_sha'],seat=seat,mode=mode,points=st['points'],terminal_tick=a.tick,hp_start=start,hp_end=end,storm_hits=storm,enemy_self_hit_events=enemy_self,own_self_hit_events=own_self,own_enemy_hit_events=own_enemy,effective_own_enemy_hits=len(effective),pure_active_win=pure,win=win,trace_sha=st['trace_sha']))
put(d/'win-owner-replay.json',dict(source=identity(),full_report_sha=sha(d/'full-report.json'),all_games=facts,scope='prototype original C natural terminal, all external opponent commands recomputed own deterministic public rival (no fallback). Effective event requires hp_before_damage>0. Pure active win excludes any enemy selfhit or storm damage.'))
for m in MODES:
 rr=[r for r in facts if r['mode']==m];print(m,'wins',sum(r['win'] for r in rr),'pure-active',sum(r['pure_active_win'] for r in rr),'effective vs events',sum(r['effective_own_enemy_hits'] for r in rr),sum(len(r['own_enemy_hit_events']) for r in rr))
