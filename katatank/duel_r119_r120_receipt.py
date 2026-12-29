"""Actual same-data original learner ablation and rejected preinjury beam study."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-r119-r120-training-response-review-v1'
def run(root,manifest,parent):
    root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R119R120TrainedButFailed' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
    r=read(f['fit_reg']);order=read(f['fit_order']);maps=read(f['fit_maps']);b=f['fit_reg'].parent
    need(r['schedule_sha']==h('fit_order') and r['holdouts_sha']==h('fit_maps') and r['batches']==len(order)==576 and r['batch']==8 and len(r['corpus'])==6 and not r['source']['dirty'],'registered actual training')
    flags=[];seen=collections.defaultdict(set);batches=collections.Counter()
    for j,x in enumerate(r['corpus']):
        d=root/x['path'];n=x['rows']
        for name,sha in x['files'].items():need(H((d/name).read_bytes())==sha,'changed original registered row source')
        y=numeric(d/'learner-view.npz','target_int16',(n,37),'<i2','h');flags.append([any(is_fire(i) and v>0 for i,v in enumerate(row)) for row in y]);need(read(d/'trace.json')['source']==x['source'],'actual original source')
    need(sum(map(len,flags))==1050 and sum(sum(x) for x in flags)==72,'real source fire-target row count')
    for g,ids in order:
        need(0<=g<6 and len(ids)==8 and all(0<=i<len(flags[g]) for i in ids),'registered batch rows')
        seen[g].update(ids);batches[g]+=1
    need(all(seen[g]==set(range(len(flags[g]))) and batches[g]==96 for g in range(6)),'complete all-source exposures')
    boundary_duplicate_batches=sum(len(set(ids))<8 for g,ids in order);need(boundary_duplicate_batches==11,'actual permutation boundary duplicate batches')
    exposure=sum(sum(flags[g][i] for i in ids) for g,ids in order);need(exposure==969,'real matched fire exposures')
    fit={}
    for arm in ('pvt','paired'):
        p=b/arm;z=read(p/'report.json');steps=[json.loads(q) for q in (p/'steps.jsonl').read_text().splitlines()];need(z['registration_sha']==h('fit_reg') and z['source']==r['source'] and z['stats_sha']==H((p/'steps.jsonl').read_bytes()) and z['trained_sha']==H((p/'trained.ckpt').read_bytes()) and z['initial_fp']==r['initial_fp'] and z['final_fp']!=z['initial_fp'] and z['samples']==4608 and z['steps']==len(steps)==576 and z['fire_target_exposures']==969,'actual trained weights')
        for k,(x,(g,ids)) in enumerate(zip(steps,order)):
            need(x['step']==k and x['game']==g and x['rows']==ids and x['samples']==8*(k+1) and x['lookahead_counter']==(k+1)%6 and x['fire_target_rows']==sum(flags[g][j] for j in ids),'exact actual original batch order')
            terms=['player_soft_weighted_loss_sum','opponent_loss_sum','opponent_soft_weighted_loss_sum'] if arm=='paired' else []
            want=.93*x['policy_loss_sum']+.6*x['value_loss_sum']+.6*x['td_loss_sum']+sum(x[k0] for k0 in terms)
            need(math.isfinite(want) and abs(want-x['loss_sum'])<.002 and all(math.isfinite(v) for v in x['gradient_norm_by_head']),'actual original objective values')
        fit[arm]=dict(steps=576,samples=4608,initial=z['initial_diag'],after=z['final_diag'],trained_sha=z['trained_sha'])
    new_maps={u['index']:u['map_sha256'] for u in maps};need(len(new_maps)==len(set(new_maps.values()))==4 and not (set(new_maps.values())&{x['map_sha'] for x in r['corpus']}),'distinct registered development geometry')
    evalout={}
    for arm in ('initial','pvt','paired'):
        p=b/'eval'/arm;z=read(p/'report.json');md=r['initial_sha'] if arm=='initial' else fit[arm]['trained_sha'];need(z['registration_sha']==h('fit_reg') and z['map_sha']==h('fit_maps') and z['model_sha']==md and len(z['facts'])==8 and z['rival']=='r109-public-v3-nearest-chase-fire-first-v1','actual fixed evaluation')
        keys=set();stats=collections.Counter()
        for q in z['facts']:
            idx,s=q['index'],q['seat'];k=f'{idx}-{s}';need((idx,s) not in keys and s in (0,1) and q['map']==new_maps[idx] and q['source']['commit']=='923c7703f20c0f45bbbd376dc83af31e5395ee65' and not q['source']['dirty'] and q['model_sha']==md,'frozen final candidate')
            keys.add((idx,s));need(q==read(p/(k+'-result.json')) and q['tape_sha']==H((p/(k+'-tape.json')).read_bytes()) and q['funnel_sha']==H((p/(k+'-funnel.json')).read_bytes()) and q['valid'] and q['score']==0 and q['timeouts_actor_rival']==[0,0] and q['self_hits']==q['pre_damage_windows']==0,'actual valid all-loss outcomes')
            funnel=read(p/(k+'-funnel.json'));tape=read(p/(k+'-tape.json'));need(len(funnel)==len(tape)>0 and all(all(math.isfinite(v) and 0<=v<=100 for v in w['ms']) for w in funnel),'actual recorded timers')
            stats.update(dict(losses=1,shots=q['shots'],hits=q['hits'],windows=q['fire_windows'],requests=q['requests']))
        need(keys=={(idx,s) for idx in new_maps for s in (0,1)},'fixed all-map paired denominator')
        evalout[arm]=dict(stats)
    need([evalout[x]['shots'] for x in ('initial','pvt','paired')]==[1,5,2] and all(s['shots']==s['hits'] and s['losses']==8 for s in evalout.values()),'real failed standard student evaluation')
    reg=read(f['beam_reg']);q=read(f['beam_result']);i=read(f['beam_ind']);need(reg['old_reg_sha']==h('type_reg') and reg['source']==i['source'] and not reg['source']['dirty'] and reg['CAP']==690 and reg['WIDTH']==2 and reg['HORIZON']==12 and len(reg['items'])==8 and len(i['facts'])==16,'matched finite original-C roots')
    c=collections.defaultdict(collections.Counter);ks=set()
    for a in i['facts']:
        idx,mode=a['index'],a['mode'];z=q[str(idx)][mode];p=f['beam_reg'].parent/f'{idx}-{mode}.json.gz'
        need((idx,mode) not in ks and H(p.read_bytes())==a['trace_sha'] and z['nodes']==a['nodes'] and not z['terminal'] and z['points'] is None and z['hits']==a['selected_hits'] and z['strict_hit_before_injury']==a['selected_preinjury_hit'] and z['self_hits']==0,'actual finite response contrast')
        ks.add((idx,mode));c[mode].update(dict(nodes=a['nodes'],hits=a['selected_hits'],exclusive=a['selected_exclusive'],prior_hit=int(a['selected_preinjury_hit'])))
    need(ks=={(j,mode) for j in range(8) for mode in ('contact','response-window')} and c['contact']['nodes']==916 and c['response-window']['nodes']==919 and c['contact']['hits']==6 and c['response-window']['hits']==7 and all(v['exclusive']==v['prior_hit']==1 for v in c.values()),'failed asymmetric-window admission')
    return dict(schema='katatank-r119-r120-training-response-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(real_fit=fit,source_rows=1050,source_fire_rows=72,matched_fire_exposures=969,permutation_boundary_duplicate_batches=boundary_duplicate_batches,strict_local_eval=evalout,beam={k:dict(v) for k,v in c.items()},originality=dict(baby_role='not present',baby_action_labels=False,parameter_origin='original own fresh V15, original real two-seat joint search labels, no copied opponent actions')),scope='Six original-C full joint own games, same registered two genuine 576-step learners; 24 final fixed local own-rival games (all valid losses). Earlier output-error developer batch excluded. R120 finite response trees stop before or at first injury, not full games. No arena/Baby assessment.',may_promote=False,open=[
        dict(id='ORIGINAL_STUDENT_WINDOW_AND_ACTIVE_STRENGTH',diagnosis='R119 all 24 valid own-rival losses. Full matched original PVT improves shots 1→5 but no active win; extra joint opponent/soft improves fitted margin but only2 shots. All three zero preinjury windows.',acceptance='Analyze actual preinjury state/action logits and physical movement reachability holding prior model/seed and opponent constant; advance only repeatable active wins, actual deadline and zero self injury. No repeat blind dosage.'),
        dict(id='ACTION_RESOLUTION_PREINJURY',diagnosis='R120 eight matched finite roots: same 1 prior-hit and 1 exclusive-window in both arms, only extra simultaneous injury hit. Narrow finite beam not global impossibility.',acceptance='Test fixed actual preinjury roots and legal finer continuous movement grid using original referee and unchanged mathematical safety semantics; determine whether representational quantization limits windows before changing model outputs. No relaxation of selfdamage safety without independent proof.')
    ])
