"""Independent actual native opponent historical coverage counterexample.
This does not import the opponent or obtain its action targets.
"""
import collections,json
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r135-native-v3-opponent-boundary-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R135NativeGateCoverageFailure' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r=read(f['report']);a=read(f['native_reg']);need(r['registration_sha']==h('native_reg') and r['source']==a['source'] and not r['source']['dirty'] and len(r['gate_sources_match_exact_old_blobs'])==10,'exact original frozen source and feature gate')
 need(r['denominators']==dict(valid_games=14,invalid_original=2,maps=4,battle_frames=10879,isolated_disappearances=56) and r['report_sha']==[dict(arm=arm,sha=h(arm+'_report')) for arm in ('warm','no-warm')] and r['roots_sha']==h('roots') and r['shots_sha']==h('shots'),'all original assigned keys and actual hashes')
 data=[json.loads(l) for l in f['roots'].read_text().splitlines()];shots=[json.loads(l) for l in f['shots'].read_text().splitlines()]
 d={};kfn=lambda x:(x['arm'],x['index'],x['seat'])
 for x in data:
    k=(*kfn(x),x['tick']);need(k not in d and x['actual_native_attested'] and x['recorded_enemy_ms']<=100 and x['any_v3_fire']==(x['v3_fire_count']>0) and (x['actual_on_exact_discrete_grid']==(x['actual_grid_index'] is not None)),'exact public historical root classification')
    d[k]=x
 need(len(d)==len(data)==120 and len(shots)==62,'complete unique actual launch and tagged root set')
 g=collections.defaultdict(list);seen=set()
 for x in shots:
    k=kfn(x);y=d[(*k,x['decision_tick'])];need((k,x['id']) not in seen and x['owner']==1-k[2] and x['launch_actual_grid_mask_admitted']==y['actual_grid_mask_admitted'] and x['launch_actual_on_grid']==y['actual_on_exact_discrete_grid'] and x['launch_any_v3_fire']==y['any_v3_fire'] and y['actual_fire_requested'] and not x['self_hit'],'actual recorded emission classification')
    if x['hit_other']:need(x['recorded_hit']['owner']==1-k[2] and x['recorded_hit']['victim']==k[2] and x['recorded_hit']['projectile_id']==x['id'] and x['recorded_hit']['tick']>=x['release_frame'],'actual attributed projectile hit')
    seen.add((k,x['id']));g[k].append(x)
 def summary(v):
    return dict(n=len(v),zero_v3_fire=sum(not x['launch_any_v3_fire'] for x in v),off_grid=sum(not x['launch_actual_on_grid'] for x in v),on_grid_mask_reject=sum(x['launch_actual_on_grid'] and not x['launch_actual_grid_mask_admitted'] for x in v),on_grid_admit=sum(x['launch_actual_on_grid'] and x['launch_actual_grid_mask_admitted'] for x in v),other_hits=sum(x['hit_other'] for x in v),self_hits=sum(x['self_hit'] for x in v))
 all_summary=summary(shots);hit_summary=summary([x for x in shots if x['hit_other']])
 need(all_summary==r['projectile_groups']['all_emitted']==dict(n=62,zero_v3_fire=49,off_grid=50,on_grid_mask_reject=10,on_grid_admit=2,other_hits=56,self_hits=0) and hit_summary==r['projectile_groups']['actually_hit_other']==dict(n=56,zero_v3_fire=43,off_grid=48,on_grid_mask_reject=6,on_grid_admit=2,other_hits=56,self_hits=0),'actual native mask coverage counterexample, no physics impossibility claim')
 keys=set();first=[]
 for x in r['matches']:
    k=kfn(x);arm,i,s=k;old=f[arm+'_report'].parent/f'{i}-{s}';z=read(old/'result.json');need(k not in keys and z['valid'] and x['trace_sha']==z['trace_sha']==H((old/'trace.jsonl').read_bytes()) and x['terminal_sha']==z['terminal_state_sha'] and x['enemy_peak_ms']<=100,'old exact natural match')
    v=sorted(g[k],key=lambda t:(t['release_frame'],t['id']));need(len(v)==x['actual_shots'] and sum(t['hit_other'] for t in v)==x['actual_hits']==4 and v[0]['id']==x['first_shot_id'],'all actual launches and first event')
    hit=min([t for t in v if t['hit_other']],key=lambda t:(t['recorded_hit']['tick'],t['id']))
    need(hit['id']==x['first_hit_id'] and hit['decision_tick']==x['first_hit_launch_root'] and hit['launch_any_v3_fire']==x['first_hit_projectile_launch_v3_any'] and hit['launch_actual_on_grid']==x['first_hit_projectile_launch_on_grid'] and hit['launch_actual_grid_mask_admitted']==x['first_hit_projectile_launch_admitted'],'actual first damage event and originating release root');first.append(hit);keys.add(k)
 need(keys==set(g) and len(keys)==14 and sum(x['battle_frames'] for x in r['matches'])==10879 and sum(x['disappearing_projectiles'] for x in r['matches'])==56 and {kfn(x) for x in r['excluded_original_invalid']}=={('warm',0,0),('no-warm',0,0)},'all 14 actual valid, both invalid unchanged')
 s=summary(first);need(s['zero_v3_fire']==r['first_hit_born_at_rejected_root']==13 and s['off_grid']==r['first_hit_launch_off_grid']==12 and s['on_grid_mask_reject']==r['first_hit_launch_on_grid_mask_reject']==2 and s['on_grid_admit']==r['first_hit_launch_on_grid_mask_admit']==0,'first hit origin shows actual opponent mismatch')
 for i in (1,2,3):need(r['root_groups']['prior_first_launch'][str(i)]['n']==r['root_groups']['prior_first_launch'][str(i)]['zero_v3_fire']==14,'all original prefirst-launch roots denied')
 return dict(schema='katatank-r135-native-v3-opponent-boundary-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(valid_old_matches=14,invalid_original=2,old_battle_frames=10879,independent_isolated_disappearances=56,actual_emissions=all_summary,actual_hits=hit_summary,first_hit_projectiles=s,original_peak_enemy_ms=r['original_enemy_clock_peak'],new_games=0,new_training_steps=0),scope='Independent exact original-C historical native-opponent replay, four authored maps paired by seat and model. No opponent source or execution, no copied actions, no new game. V3 sufficient public geometry and discrete support exclude many actual successful legal original game opponent reactions; refusal is not physical impossibility. This exposes a curriculum coverage gap, not justification to weaken own anti-self-injury safety.',may_promote=False,open=[dict(id='NATIVE_OPPONENT_RESPONSE_COVERAGE',diagnosis='49/62 actual opponent emission roots, 43/56 actual damage projectile launch roots have zero V3 fire; first damage projectile 13/14 born at rejected root, all14 exact command not admitted (12 off-grid,2 grid reject). Actual original C verifies damage. V3-only own rival encounters do not represent this observed response distribution.',acceptance='Develop independent own-rival public official-game-legal continuous/risk action response rather than imitating private opponent. Retain own strict V3 safety and legitimate public observation. Use true fixed-response/marginal own original root search targets with complete PVT/TD natural terminal, no fabricated opposing 37-dim labels; measure all actual per-call times and heldout ordinary active results before Baby.')])
