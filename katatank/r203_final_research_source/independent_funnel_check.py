import json,hashlib,collections,zipfile,gzip,io,math
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parents[1];D=Path(__file__).parent;S=W/'r203-full48-fire-diagnosis';P=W/'r203-course-batched';A=P/'archives';H=lambda b:hashlib.sha256(b).hexdigest();sha=lambda p:H(p.read_bytes());read=lambda p:json.loads(p.read_bytes())
R=read(S/'actual/report.json');assert sha(S/'actual/report.json')=='044d9144282a59226d6ded528c04b3e51ad7bc2abfc7d40365390d21be396666' and sha(S/'actual/rows.jsonl')==R['rows_sha'] and sha(S/'diagnose.py')==R['source_sha'] and sha(S/'authorization-final48.json')==R['auth_sha']
rows=[json.loads(l) for l in (S/'actual/rows.jsonl').read_text().splitlines()];assert len(rows)==len({x['row_id'] for x in rows})==4745
reg=read(P/'registration.json');ks={k['key']:k for k in reg['keys']};games=collections.defaultdict(list);groups=collections.defaultdict(list)
def metrics(xs):
 return dict(roots=len(xs),funnel=dict(collections.Counter(x['funnel'] for x in xs)),no_emission=dict(collections.Counter(x['no_emission_reason'] for x in xs if x['no_emission_reason'])),legal_fire=sum(x['legal_fire']>0 for x in xs),fire_visit=sum(x['fire_visits']>0 for x in xs),selected_fire=sum(x['chosen_fire'] for x in xs),emission=sum(x['own_emitted'] for x in xs),hits=sum(x['actual_hit_count'] for x in xs),strict_hits=sum(x['actual_hit_count'] for x in xs if x['strict_preinjury']),strict_hit_roots=sum(bool(x['actual_hit_count']) and x['strict_preinjury'] for x in xs),hint_fire=sum(x['guide_hint_fire']for x in xs),hint_visited=sum(x['guide_hint_visits']>0 for x in xs),hint_chosen=sum(x['guide_hint_chosen']for x in xs),wall_frames=sum(x['motion'].get('own_wall_projection_frames',0)for x in xs),wall_loss=sum(x['motion'].get('own_wall_projection_total',0)for x in xs),fire_mass=sum(x['raw_legal_fire_mass']for x in xs),close_112=sum(x['distance']<=112 and not x['prep']for x in xs),value_positive=sum(x['root_wl']>0 for x in xs),over100=sum(x['search_ms']>100 for x in xs))
def eq(a,b):
 assert set(a)==set(b)
 for k in a:assert math.isclose(a[k],b[k],abs_tol=1e-10) if isinstance(a[k],float) else a[k]==b[k],(k,a[k],b[k])
for x in rows:
 k=ks[x['game']];assert (x['layout'],x['hero'],x['opponent'],x['mode'],x['seed'],x['map'])==(k['index'],k['hero'],k['opponent'],k['mode'],k['seed'],k['map_sha'])
 cond=[x['prep'],not x['prep'] and not x['legal_fire'],not x['prep'] and x['legal_fire'] and not x['fire_visits'],not x['prep'] and x['fire_visits'] and not x['chosen_fire'],not x['prep'] and x['chosen_fire'] and not x['own_emitted'],not x['prep'] and x['own_emitted'] and bool(x['actual_hit_count']),not x['prep'] and x['own_emitted'] and not x['actual_hit_count']]
 assert sum(bool(c) for c in cond)==1
 cat=['preparation','battle_no_legal_V3_fire','legal_no_fire_visit','fire_visit_not_selected','selected_fire_not_emitted','emitted_hit','emitted_no_hit'][next(i for i,v in enumerate(cond) if v)];assert cat==x['funnel']
 assert x['strict_preinjury']==(not x['prep'] and (x['first_injury_tick'] is None or x['tick']<x['first_injury_tick']))
 if cat=='selected_fire_not_emitted':
  assert x['clock'] and all(c['cooldown']>0 and c['free_slots']>0 and c['pool_free'] and c['emitted']==0 for c in x['clock']) and x['no_emission_reason']=='cooldown_all_frames'
 else:assert x['no_emission_reason'] is None
 games[x['game']].append(x)
 for key in ('mode','opponent','layout','hero'):groups[(key,str(x[key]))].append(x)
 groups[('mode_opponent',x['mode']+'-'+x['opponent'])].append(x)
 if x['strict_preinjury']:groups[('mode_preinjury',x['mode'])].append(x)
eq(metrics(rows),R['all'])
for (dim,k),xs in groups.items():
 if dim!='hero':eq(metrics(xs),R['groups'][dim][k])
assert set(games)==set(ks)
samples=0;blocked=0;strict_actual=collections.Counter();stages=collections.Counter()
for i in range(6):
 with zipfile.ZipFile(A/f'stage-{i}.zip') as z:
  for name in reg['stages'][i]['keys']:
   xs=games[name];k=ks[name];hero=k['hero'];p='g0/'+name+'/';receipt=json.loads(z.read(p+'receipt.json'));f=read(W/f'r203-stage{i}-independent/{name}.json')
   rb=z.read(p+'learner.npz');assert H(rb)==receipt['learner_sha']; assert [x['row_id'] for x in xs]==receipt['row_ids']; assert xs[-1]['after_sha']==receipt['terminal_sha']
   with np.load(io.BytesIO(rb),allow_pickle=False) as d:
    for j,x in enumerate(xs):
     assert d['tick'][j]==x['tick'] and d['chosen'][j]==x['chosen'] and np.flatnonzero(d['legal'][j] & (np.arange(97)>=8) & (np.arange(97)%2==0)).tolist()==x['legal_fire_ids'] and d['search_visits'][j,8::2].sum()==x['fire_visits'] and d['target_int16'][j,8::2].sum()==x['processed_fire_target']
     if j:assert xs[j-1]['after_sha']==x['before_sha']
     if not j or x['chosen_fire'] or j==len(xs)-1:
      q=receipt['root_files'][j];blob=z.read(p+q['json']);t=json.loads(gzip.decompress(blob));assert H(blob)==q['json_sha'] and t['before_sha']==x['before_sha'] and t['after_sha']==x['after_sha'] and t['actual_joint']==x['actual_joint'] and t['emitted'][hero]==x['own_emitted'] and t['events']==x['events'];samples+=1
      if x['no_emission_reason']:
       clk=t.get('frames');assert clk is not None;blocked+=1
   assert sum(x['own_emitted']for x in xs)==receipt['shots'][hero]==f['shots'][hero] and sum(x['actual_hit_count']for x in xs)==receipt['hits'][hero]==f['hits'][hero]
   first=f['first_own_injury_root_tick']; real={q['birth_row_id'] for q in f['first_attributed_enemy_hit_by_own_projectile'] if first is None or max(q['birth_root_tick'],q['hit_root_tick'])<first}; rr={x['row_id'] for x in xs if x['strict_preinjury'] and x['actual_hit_count']};assert real==rr;strict_actual[k['mode']]+=len(real);stages[i]+=len(xs)
   m=next(g for g in R['games'] if g['key']['key']==name);eq(metrics(xs),m['metrics']);eq(metrics([x for x in xs if x['strict_preinjury']]),m['preinjury'])
same_total=0;common_total=0;diff_total=0
for q in R['pairs']:
 a,b=games[q['control']],games[q['guide']];ka,kb=ks[q['control']],ks[q['guide']]
 assert all(ka[n]==kb[n] for n in ('seed','map_sha','cap_seed','behavior_seeds','prior_seed_base','hero','opponent')) and a[0]['before_sha']==b[0]['before_sha']
 aa={x['tick']:x for x in a};bb={x['tick']:x for x in b};ts=sorted(set(aa)&set(bb));same=[t for t in ts if aa[t]['before_sha']==bb[t]['before_sha']];diff=[t for t in same if any(aa[t][k]!=bb[t][k]for k in ('chosen','fire_visits','legal_fire'))]
 assert len(ts)==q['common_tick_count'] and len(same)==q['exact_same_state_roots'] and diff==[x['tick']for x in q['same_state_action_or_fire_visit_diff']]
 assert next((t for t in ts if aa[t]['before_sha']!=bb[t]['before_sha']),None)==q['first_state_divergence_tick'] and next((t for t in ts if aa[t]['actual_joint']!=bb[t]['actual_joint']),None)==q['first_action_divergence_tick']
 same_total+=len(same);common_total+=len(ts);diff_total+=len(diff)
with zipfile.ZipFile(W/'R160-code/katatank/vendor/referee-source.zip') as z:b=z.read('referee.c');assert b'tk->fire && tk->cooldown <= 0 && tk->inFlight < tk->maxBullets' in b and b'if (S->tanks[i].cooldown > 0) S->tanks[i].cooldown--' in b
out=dict(report_sha=sha(S/'actual/report.json'),rows_sha=R['rows_sha'],original_c_sha=H(b),metrics=metrics(rows),groups={dim+'-'+k:metrics(xs) for (dim,k),xs in groups.items()},stages=dict(stages),trace_samples=samples,cooldown_blocked_samples=blocked,strict_actual=dict(strict_actual),pairs=dict(count=24,common=common_total,same=same_total,diff=diff_total),scope='All 4745 rows/NPZ independently recalculated; sampled original raw traces and exact receipt/independent physical hit totals. No new full physical replay, no changes; masked prior not unmasked, noncommon trajectory associations not causal.')
(D/'report.json').write_text(json.dumps(out,indent=2)+'\n');print('PASS',samples,blocked,strict_actual,stages,same_total,common_total,diff_total)
