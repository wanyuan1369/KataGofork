"""Single paired original no-lr-warmup ablation; fixed R119 data and development maps."""
from katatank.duel_r119_fit import *
from katatank.duel_r119_eval import matchup,arena,Oracle,compiler,RESPONSE_ID
from katatank.checkpoint import optimizer_digest
from collections import Counter
import sys,subprocess
OLD=BASE/'r119-fit';OUT=BASE/'r124-schedule'
REFERENCES=['registration.json','order.json','holdouts.json','pvt/report.json','pvt/steps.jsonl','pvt/trained.ckpt','eval/pvt/report.json']+['eval/pvt/'+f'{i}-{s}-{f}.json' for i in range(4) for s in (0,1) for f in ('tape','funnel','result')]
def check():
    reg=read(OUT/'registration.json')
    assert reg['source']==identity()
    assert all(digest(OLD/f)==h for f,h in reg['references'].items())
    assert digest(CK)==reg['initial_sha'] and reg['features']==FEATURE_SCHEMA
    return read(OLD/'registration.json'),reg
def register():
    OUT.mkdir(exist_ok=False)
    r=read(OLD/'registration.json');warm=read(OLD/'pvt/report.json')
    assert r['schedule_sha']==digest(OLD/'order.json') and r['holdouts_sha']==digest(OLD/'holdouts.json') and warm['trained_sha']==digest(OLD/'pvt/trained.ckpt') and r['initial_sha']==digest(CK)
    dump(OUT/'registration.json',dict(source=identity(),features=FEATURE_SCHEMA,initial_sha=digest(CK),initial_fp=FP,references={f:digest(OLD/f) for f in REFERENCES},old_source=r['source'],prior_eval_source=read(OLD/'eval/pvt/report.json')['facts'][0]['source'],recipe='exact original train.py -no-lr-warmup bool only; lr_scale=1, original PVT, SGD, Lookahead6, SWA96, batch8, 576 steps, all 1050 rows same 4608 exposure and 969 fire exposures; 8 R119 fixed already-seen developer matches',scope='no Baby, no official, no blind promotion, no replacement losses, no clipping scaling'))
def train():
    r,reg=check()
    ds=[];ts=[];facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);lib=compile_at(d/'prior');tdlib=build_td(d)
        for u in r['corpus']:
            p=BASE/u['path'];assert all(digest(p/f)==s for f,s in u['files'].items())
            reader=original.read_verified if u['path'].startswith('r115') else guided.read_verified
            data=reader(p,lib);paired(data);td=targets(tdlib,data,361);assert np.array_equal(td,np.load(p/'td.npy',allow_pickle=False))
            facts.append(dict(path=u['path'],rows=len(td),fire_target_rows=int(data['target_int16'][:,FIRE].any(1).sum()),td_sha=sha(td.tobytes())))
            ds.append(data);ts.append(td)
    assert sum(len(x) for x in ts)==1050
    dump(OUT/'source-review.json',facts)
    t=TrainerStep(load_checkpoint(CK,expected_file_sha256=reg['initial_sha']).model,BS,swa_period=96,research_no_lr_warmup=True)
    assert model_fingerprint(t.model)==FP
    warm=load_checkpoint(OLD/'pvt/trained.ckpt',expected_file_sha256=reg['references']['pvt/trained.ckpt'],expected_no_lr_warmup=False)
    warm_lr=[float(g['lr']) for g in warm.optimizer.param_groups];warm_wd=[float(g['weight_decay']) for g in warm.optimizer.param_groups]
    nw_lr=[float(g['lr']) for g in t.optimizer.param_groups];nw_wd=[float(g['weight_decay']) for g in t.optimizer.param_groups]
    assert all(math.isclose(x,20*y,rel_tol=1e-12) for x,y in zip(nw_lr,warm_lr));assert nw_wd==warm_wd
    init=diagnose(t.model,ds);assert init==read(OLD/'pvt/report.json')['initial_diag']
    exposure=0;stats=[];oldstats=[json.loads(x) for x in (OLD/'pvt/steps.jsonl').read_text().splitlines()]
    for k,(j,rows) in enumerate(read(OLD/'order.json')):
        ids=np.array(rows);metric=t.step(ds[j],ts[j],ids);grad=t.model.policy_head.conv2p.weight.grad.reshape(t.model.policy_head.num_policy_outputs,ACTION_COUNT,-1)
        f=int(ds[j]['target_int16'][ids][:,FIRE].any(1).sum());exposure+=f
        metric.update(step=k,game=j,rows=rows,fire_target_rows=f,gradient_norm_by_head=[float(torch.linalg.vector_norm(g)) for g in grad])
        assert (j,rows,f)==(oldstats[k]['game'],oldstats[k]['rows'],oldstats[k]['fire_target_rows'])
        assert metric['research_lr']==nw_lr and metric['research_wd']==nw_wd
        if k==0:
            # Exact common gradient and losses before treatment acts on weights.
            for key in ('policy_loss_sum','value_loss_sum','td_loss_sum','gradient_norm_by_head'):
                assert metric[key]==oldstats[k][key],key
        with (OUT/'steps.jsonl').open('a') as out:out.write(json.dumps(metric,separators=(',',':'))+'\n')
        stats.append(metric)
        if (k+1)%96==0:
            save_checkpoint(t,OUT/f'partial-{k+1}.ckpt','b2c16');print('R124',k+1,metric['loss_sum'],flush=True)
    final=diagnose(t.model,ds);ck=OUT/'trained.ckpt';save_checkpoint(t,ck,'b2c16')
    sh=digest(ck);negative={}
    for name,args in [('omitted',{}),('false',{'expected_no_lr_warmup':False}),('old-warm-as-no-warmup',{'expected_no_lr_warmup':True})]:
        p=OLD/'pvt/trained.ckpt' if name=='old-warm-as-no-warmup' else ck
        try:load_checkpoint(p,expected_file_sha256=digest(p),**args)
        except ValueError as e:negative[name]=str(e)
        else:raise AssertionError('accepted '+name)
    rest=load_checkpoint(ck,expected_file_sha256=sh,expected_no_lr_warmup=True,expected_processed_joint_opponent=False)
    after=model_fingerprint(rest.model);assert after==model_fingerprint(t.model) and after!=FP and rest.state['global_step_samples']==4608 and exposure==969 and rest.research_no_lr_warmup
    assert optimizer_digest(rest.optimizer.state_dict())==optimizer_digest(t.optimizer.state_dict())
    cap=stats[0]['research_clip_cap'];assert all(s['research_clip_cap']==cap for s in stats)
    dump(OUT/'train-report.json',dict(source=identity(),initial_fp=FP,final_fp=after,trained_sha=sh,stats_sha=digest(OUT/'steps.jsonl'),registration_sha=digest(OUT/'registration.json'),samples=4608,steps=576,fire_target_exposures=exposure,corpus_rows=1050,init_diag=init,final_diag=final,warm_diag=read(OLD/'pvt/report.json')['final_diag'],warm_lr=warm_lr,no_warmup_lr=nw_lr,warm_wd=warm_wd,no_warmup_wd=nw_wd,clip_cap=cap,clipped=sum(x['research_preclip_norm']>cap for x in stats),max_preclip=max(x['research_preclip_norm'] for x in stats),first_batch_exact_losses_and_head_gradient=True,negative_restore=negative,optimizer_digest=optimizer_digest(rest.optimizer.state_dict()),swa_count=int(rest.swa_model.n_averaged)))
def eval_and_compare():
    _,reg=check();r=read(OUT/'train-report.json');assert r['registration_sha']==digest(OUT/'registration.json')
    nw=load_checkpoint(OUT/'trained.ckpt',expected_file_sha256=r['trained_sha'],expected_no_lr_warmup=True).model.eval()
    warm=load_checkpoint(OLD/'pvt/trained.ckpt',expected_file_sha256=reg['references']['pvt/trained.ckpt'],expected_no_lr_warmup=False).model.eval()
    compiler();d=OUT/'eval';d.mkdir();facts=[];obsrows=[]
    old=read(OLD/'eval/pvt/report.json')
    oldfacts={(x['index'],x['seat']):x for x in old['facts']}
    with tempfile.TemporaryDirectory() as tmp:
        o=Oracle(tmp)
        for row in read(OLD/'holdouts.json'):
            for s in [0,1]:
                stat,tape,funnel=matchup(row,s,nw,o);k=f"{row['index']}-{s}"
                dump(d/(k+'-tape.json'),tape);dump(d/(k+'-funnel.json'),funnel)
                stat.update(source=identity(),model_sha=r['trained_sha'],model_fp=r['final_fp'],tape_sha=digest(d/(k+'-tape.json')),funnel_sha=digest(d/(k+'-funnel.json')))
                dump(d/(k+'-result.json'),stat);facts.append(stat)
                oldstat=oldfacts[(row['index'],s)]
                # Audit both models on precisely identical actual encountered roots, independently of clocks.
                for arm,tp,fn,first in [('warm',OLD/'eval/pvt'/(k+'-tape.json'),OLD/'eval/pvt'/(k+'-funnel.json'),oldstat['first_damage']),('no-warm',d/(k+'-tape.json'),d/(k+'-funnel.json'),stat['first_damage'])]:
                    a=arena(row)
                    true_tape=read(tp);true_funnel=read(fn)
                    for (tick,acts),z in zip(true_tape,true_funnel,strict=True):
                        assert tick==a.tick==z['tick']
                        if first is None or tick<=first:
                            from katatank.nn_features import encode_public
                            en=encode_public(*a.observation(s));ids=np.flatnonzero(en[2]);rec={}
                            for name,model in [('warm',warm),('no-warm',nw)]:
                                with torch.inference_mode():lo=forward(model,*[torch.from_numpy(np.stack([v])) for v in en])[0][0,0].numpy()
                                ix=int(lo.argmax());l=lo[ids];alt=np.delete(l,np.flatnonzero(ids==ix))
                                rec[name]=dict(action=ix,margin=float(lo[ix]-alt.max()) if len(alt) else None,legal_logits=[float(v) for v in l])
                            assert rec[arm]['action']==z['action']
                            obsrows.append(dict(map=row['index'],seat=s,arm=arm,tick=tick,strict_before_injury=first is None or tick<first,legal=ids.tolist(),models=rec))
                        a.advance(acts)
                        from katatank.duel_r118_joint import native_sha
                        assert native_sha(a)==z['after_sha']
                    assert a.terminal and native_sha(a)==(oldstat if arm=='warm' else stat)['terminal_sha']
                print('R124 eval',k,stat['score'],stat['first_damage'],stat['shots'],stat['hits'],stat['valid'],flush=True)
    with (OUT/'observations.jsonl').open('w') as fp:
        for a in obsrows:fp.write(json.dumps(a,separators=(',',':'))+'\n')
    def sumarm(fs):
        return dict(games=len(fs),valid=sum(x['valid'] for x in fs),wins=sum(x['valid'] and x['score']==100 for x in fs),losses=sum(x['valid'] and x['score']==0 for x in fs),draws=sum(x['valid'] and x['score']==50 for x in fs),shots=sum(x['shots'] for x in fs),hits=sum(x['hits'] for x in fs),self_hits=sum(x['self_hits'] for x in fs),timeout_games=sum(not x['valid'] for x in fs),pre_damage_windows=sum(x['pre_damage_windows'] for x in fs),first_damage_ticks=[x['first_damage'] for x in fs],actor_peak_ms=max(x['peak_actor_rival'][0] for x in fs))
    mass={}
    for arm in ['warm','no-warm']:
        rs=[x for x in obsrows if x['arm']==arm];b=[x for x in rs if x['tick']>=60 and x['strict_before_injury']]
        mass[arm]=dict(rows=len(rs),changed=sum(x['models']['warm']['action']!=x['models']['no-warm']['action'] for x in rs),strict_battle_rows=len(b),strict_battle_changed=sum(x['models']['warm']['action']!=x['models']['no-warm']['action'] for x in b),warm_actions=dict(Counter(x['models']['warm']['action'] for x in b)),no_warm_actions=dict(Counter(x['models']['no-warm']['action'] for x in b)))
    dump(OUT/'eval-report.json',dict(source=identity(),registration_sha=digest(OUT/'registration.json'),train_report_sha=digest(OUT/'train-report.json'),warm_baseline=sumarm(old['facts']),no_warmup=sumarm(facts),facts=facts,identical_observation_diagnosis=mass,observations_sha=digest(OUT/'observations.jsonl'),scope='same already-seen 4 maps x 2 seats, local two clocks; no promotion or causal generalization beyond these fixed rows'))
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    {'register':register,'train':train,'eval':eval_and_compare}[sys.argv[1]]()
