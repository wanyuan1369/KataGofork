"""Actual source-derived physical features and failed matched learner ablation."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-r128-r130-geometry-ablation-v1'
def run(root,manifest,parent):
    root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R128R130TrueGeometryNoTransfer' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
    z=read(f['geo_report']);a=read(f['geo_ind']);g=read(f['geo_result'])
    need(a['source_report_sha']==g['report_sha']==h('geo_report') and h('geo_spatial_audit')==g['spatial_only_report_sha'] and z['source']==g['source'] and not z['source']['dirty'] and z['rows']==a['counts']['rows']==1520 and z['battle_rows']==a['counts']['battle']==1100 and z['pose_frame_cases']==a['counts']['pose_frames']==66000 and z['pose_max_error']==a['counts']['maxerr']==0 and z['wall_projected_action_cases']==a['counts']['wall_cases']==202 and a['old_weight_rejected'],'actual physical geometry proof')
    need(a['fixtures']['old_alias']==a['fixtures']['new_separated']==23 and a['R122']['pair']['old_full_alias']==0 and a['R122']['pair']['old_spatial_alias']==2 and a['R122']['pair']['new_gap_alias']==0 and a['R122']['pair']['pairs']==736 and a['early']==dict(chosen_improve=113,improve33=346,raw_visit_improve=219,rows=366),'actual mathematical distinction, not hidden-state proof of victory')
    r=read(f['fit_reg']);fresh=read(f['fresh']);auth=read(f['authorization']);res=read(f['fit_result']);b=f['fit_reg'].parent
    need(h('fit_reg')==fresh['registration_sha']==auth['registration_sha'] and h('fresh')==auth['fresh_pair_sha'] and auth['independent_review_sha']==h('geo_ind') and auth['approved_to_train'] and fresh['model_tensors_equal']==47 and fresh['swa_tensors_equal']==48 and fresh['optimizer_exact'] and fresh['optimizer_updates']==0 and fresh['arms'][0]['tensor_hashes']==fresh['arms'][1]['tensor_hashes'] and fresh['arms'][0]['fp']!=fresh['arms'][1]['fp'],'actual fresh same-tensor authorization')
    for u in fresh['arms']:need(H((b/u['path']).read_bytes())==u['sha'] and u['samples']==u['optimizer_slots']==0,'fresh actual weights')
    need(h('fit_order')==r['order_sha'] and h('fit_maps')==r['maps_sha'] and len(r['corpus'])==14 and r['rows']==1520 and r['samples']==10752 and r['steps']==1344,'actual full fixed source subscription')
    need(any(x['path']=='r127-fit/transfer-maps.json' and x['sha']==m['closed_plan_sha'] for x in r['excluded_previously_opened_maps']),'explicit old gate geometry was read in exclusion registration; no longer blind')
    # The R130 registration source read R127 gate-closed map geometry for
    # exclusion; it did not consume those rows or evaluate those maps. Keep
    # prior gate red and mark that old geometry as seen. Never parse it here.
    flags=[];cover=collections.defaultdict(set);bags=collections.Counter()
    for i,x in enumerate(r['corpus']):
        p=root/x['path'];n=x['rows'];need(x['index']==i and H((root/x['new_spatial']).read_bytes())==x['new_spatial_sha'],'exact converted spatial file')
        for k,sha in x['files'].items():need(H((p/k).read_bytes())==sha,'unchanged actual source row')
        y=numeric(p/'learner-view.npz','target_int16',(n,37),'<i2','h');flags.append([any(is_fire(ai) and v>0 for ai,v in enumerate(t)) for t in y])
    order=read(f['fit_order']);need(len(order)==1344,'fixed all source steps')
    for g,ids in order:need(0<=g<14 and len(ids)==8 and all(0<=j<len(flags[g]) for j in ids),'fixed source row');cover[g].update(ids);bags[g]+=1
    need(all(cover[g]==set(range(len(flags[g]))) and bags[g]==96 for g in range(14)) and sum(map(len,flags))==1520 and sum(sum(flags[g][j] for j in ids) for g,ids in order)==2688,'true equal all-row exposures')
    summary={};tapes={}
    for arm in ('legacy','geometry'):
        p=b/arm;q=read(p/'report.json');ev=read(b/'eval'/arm/'report.json')
        need(q['registration_sha']==ev['registration_sha']==h('fit_reg') and q['source']==ev['source']==r['source'] and not r['source']['dirty'] and q['trained_sha']==ev['model_sha']==H((p/'trained.ckpt').read_bytes()) and q['steps_sha']==H((p/'steps.jsonl').read_bytes()) and q['samples']==10752 and q['steps']==1344 and q['fire_target_exposures']==2688,'actual same data training')
        steps=[json.loads(line) for line in (p/'steps.jsonl').read_text().splitlines()];need(len(steps)==1344,'actual steps')
        for i,(u,(g,ids)) in enumerate(zip(steps,order)):
            need(u['step']==i and u['game']==g and u['rows']==ids and u['samples']==8*(i+1) and u['fire_target_rows']==sum(flags[g][j] for j in ids) and u['research_lr']==[6e-5]*4+[3e-5]*2 and math.isfinite(u['loss_sum']) and abs(.93*u['policy_loss_sum']+.6*u['value_loss_sum']+.6*u['td_loss_sum']-u['loss_sum'])<.002,'actual original no-warmup same data')
        t={};keys=set();out=collections.Counter()
        for x in ev['facts']:
            i,s=x['index'],x['seat'];k=f'{i}-{s}';d=b/'eval'/arm
            need((i,s) not in keys and 0<=i<4 and s in (0,1) and x==read(d/(k+'-result.json')) and x['tape_sha']==H((d/(k+'-tape.json')).read_bytes()) and x['funnel_sha']==H((d/(k+'-funnel.json')).read_bytes()) and x['valid'] and x['score']==0 and x['self_hits']==x['enemy_self_hits']==x['preinjury_windows']==x['preinjury_hits']==0 and x['storm']==[0,0] and x['timeouts']==[0,0] and max(x['peak_ms'])<=100,'actual failed timed geometry candidate')
            keys.add((i,s));t[k]=(x['tape_sha'],x['terminal_sha']);out.update(dict(losses=1,shots=x['shots'],hits=x['hits']))
        need(len(keys)==8 and out=={'losses':8,'shots':1,'hits':1},'full8 failed')
        summary[arm]=dict(losses=8,shots=1,hits=1,actual_samples=10752,actual_steps=1344);tapes[arm]=t
    need(tapes['legacy']==tapes['geometry'] and res['identical_action_tapes']==res['identical_terminal']==8 and res['matched_decisions']==306 and not res['promotion'],'exact identical failed behaviors, no promotion')
    return dict(schema='katatank-r128-r130-geometry-ablation-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(geometry_rows=1520,physical_frames=66000,pose_error=0,old_full_aliases_fixed=23,same_mask_old_complete_alias=0,strict_early_static_improvement_rows=346,prior_chosen_improved=113,ablation=summary,actual_matched_decisions=306,old_gate_map_geometry_read_for_exclusion=True,old_gate_map_not_tested=True,old_gate_still_failed=True),scope='Independent source-derived static geometry (not enemy prediction, push handling, or fire certificate). Actual matched two-schema training with fresh equal random tensors and original PVT/no-warmup (both arms). All sixteen actual own-rival valid losses; identical behaviors. R130 registration parsed R127 previously gated geometry for exclusion only; never its game data, never evaluated those maps; do not describe as unopened or use as future blind. No user formal blind or Baby/official result.',may_promote=False,open=[
        dict(id='ORDINARY_LONG_RANGE_TRANSFER',diagnosis='R128 correct physical features fix actual legacy aliases; R130 true same-data/fresh original PVT 1344-step arms still produce exactly identical 8/8 valid losses. More local features or dose alone do not solve long navigation.',acceptance='Prioritize real ordinary long route/active-window teacher and subsequent original full-game target learning before repeating local feature variants.'),
        dict(id='CLOSED_MAP_METADATA_BOUNDARY',diagnosis='R130 registration read R127 closed candidate map geometry to exclude it from new data; old gate remains false, no old map games, but these geometries are now seen and not eligible for any blind claim.',acceptance='Freeze all future closed rosters with separate digest-only manifest and independent verifier; only compare public geometry digests while training, never parse closed geometry or use its actions. Preserve original unopened game state and disclose read boundary accurately.')
    ])
