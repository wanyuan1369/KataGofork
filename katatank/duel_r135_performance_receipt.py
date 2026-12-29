"""True repeated existing-cache/copier and 8-visit root performance only."""
import collections,json,statistics
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r135-actual-root-performance-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R135ActualRootPerformance' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 a=read(f['profile']);ar=read(f['profile_reg']);b=read(f['combo']);br=read(f['combo_reg']);c=read(f['eight']);cr=read(f['eight_reg'])
 need(a['registration_sha']==h('profile_reg') and b['registration_sha']==h('combo_reg') and c['registration_sha']==h('eight_reg') and br['previous_report_sha']==h('profile') and br['previous_registration_sha']==h('profile_reg') and cr['old_16_combo_sha']==h('combo') and ar['weight_sha']==br['weight_sha']==cr['weight_sha']==h('weight') and ar['r133_reg_sha']==h('r133_reg') and ar['r133_maps_sha']==h('r133_maps'),'fixed earlier exact root and own model provenance')
 need(ar['visits']==16 and ar['depth']==2 and ar['repetitions']==br['repetitions']==cr['repetitions']==3 and cr['visits']==8 and cr['far_depth']==1 and cr['near_depth']==2 and cr['cache'] and cr['fast_copy'],'actual fixed different budget, not strength equivalence')
 need(a['source']==ar['source'] and b['source']==br['source'] and c['source']==cr['source'] and all(not z['source']['dirty'] for z in (a,b,c)) and len(a['facts'])==len(b['facts'])==len(c['facts'])==4,'actual clean sample scope')
 clocks=collections.defaultdict(list);cover=[]
 def proof(z,budget):
    need(len(z['visits'])==len(z['legal'])==2 and all(len(x)==37 for x in z['visits']+z['legal']) and sum(v for acts,v in z['joint'])==budget,'actual fixed budget roots')
    cnt=[collections.Counter(),collections.Counter()]
    for acts,v in z['joint']:
       need(v>0 and len(acts)==2 and all(0<=x<37 and z['legal'][i][x] for i,x in enumerate(acts)),'legal joint root')
       for i,x in enumerate(acts):cnt[i][x]+=v
    need(all([cnt[i][j] for j in range(37)]==z['visits'][i] and z['legal'][i][z['chosen'][i]] for i in (0,1)),'actual joint count marginal and chosen')
    return H(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
 for i,(x,y,z) in enumerate(zip(a['facts'],b['facts'],c['facts'])):
    p=read(f['profile'].parent/f'root{i}-evidence.json');q=read(f['combo'].parent/f'root{i}-evidence.json');r=read(f['eight'].parent/f'root{i}-evidence.json')
    need(x['index']==y['index']==z['index']==i and x['root']==y['root']==z['root']==p['root']==q['root']==r['root'] and x['proof_sha']==p['proof_sha']==q['proof_sha']==proof(p['proof'],16) and q['exact_all_semantic_fields'] and q['prior_library_sha']==q['current_library_sha'] and y['evidence_sha']==H((f['combo'].parent/f'root{i}-evidence.json').read_bytes()) and x['evidence_sha']==H((f['profile'].parent/f'root{i}-evidence.json').read_bytes()),'16 actual unchanged semantics copy/cache proof')
    for key,run,mode,expected in [('baseline',p['runs'],'baseline',x['baseline_ms']),('cache',p['runs'],'cache',x['cache_ms']),('combo_default',q['runs'],'default',y['baseline_ms']),('combo_fast',q['runs'],'fast',y['fast_ms'])]:
       v=[u['total_ms'] for u in run if u['mode']==mode];need(v==expected and len(v)==3 and all(t>0 for t in v),'actual unprofiled repeated clocks');clocks[key]+=v
    need(r['budget']==z['budget']==8 and r['depth']==z['depth']==(1 if i<2 else 2) and r['proof_sha']==z['proof_sha']==proof(r['proof'],8) and r['joint_sum']==z['joint_sum']==8 and r['joint_positive']==z['joint_positive']==len(r['proof']['joint']) and r['actual_chosen']==z['actual_chosen']==r['proof']['chosen'] and r['times']==z['times'] and len(r['times'])==3,'distinct actual8 recipe only')
    raw=[sum(n>0 for n in a) for a in r['proof']['visits']];processed=[sum(n>0 for n in a) for a in r['proof']['target_int16']]
    need(raw==r['raw_positive_per_seat']==z['raw_positive_per_seat'] and processed==r['processed_positive_per_seat']==z['processed_positive_per_seat'] and min(raw+processed)>=2,'true multi-action coverage')
    clocks['eight'] += [u['total_ms'] for u in r['times']];cover.append(dict(raw=raw,processed=processed,joint=r['joint_positive']))
 means={k:statistics.mean(v) for k,v in clocks.items()};need(all(abs(x-y)<1e-7 for x,y in [(means['baseline'],a['mean_baseline_ms']),(means['cache'],a['mean_cache_ms']),(means['combo_default'],b['mean_default_ms']),(means['combo_fast'],b['mean_fast_ms']),(means['eight'],c['mean_actual_root_ms'])]) and min(clocks['eight'])==c['min_root_ms'] and max(clocks['eight'])==c['max_root_ms'],'real arithmetic clock summaries')
 return dict(schema='katatank-r135-actual-root-performance-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(roots=4,repetitions=3,means_ms=means,eight_actual_min_ms=min(clocks['eight']),eight_actual_max_ms=max(clocks['eight']),eight_coverage=cover,actual_new_games=0),scope='Fixed four real old R133 roots, same original prior/visit/target semantics only for equivalent 16-visit cache/fast-copy runs. Different 8-visit far1/near2 repeat only itself. Measured local unprofiled wall clock distinct from cProfile. No whole game/website strength or global time guarantee.',may_promote=False,open=[dict(id='PERFORMANCE',diagnosis='Actual existing root cache and primitive copy remove redundant public observation computation with same 16-visit semantics on four saved roots; fixed 8-visit experiment multi-action and faster but near still >100ms and cannot infer equal strength.',acceptance='Keep existing opt-in contexts and exact root provenance; confirm full new teacher time and actual PVT/TD targets, no clock invalid promoted to deployed win; further original cap-randomization semantics need independent test.')])
