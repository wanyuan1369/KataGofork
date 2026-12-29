"""Real paired early-temperature courses and original optimizer contrasts."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-r123-r125-temperature-schedule-v1'
def full_local(base,rows,maps,model,source):
    keys=set();z=collections.Counter()
    for a in rows:
        idx,s=a['index'],a['seat'];k=f'{idx}-{s}';need((idx,s) not in keys and s in (0,1) and a['map']==maps[idx] and a['model_sha']==model and a['source']==source and not source['dirty'],'actual fixed local source/game')
        keys.add((idx,s));need(a==read(base/(k+'-result.json')) and a['tape_sha']==H((base/(k+'-tape.json')).read_bytes()) and a['funnel_sha']==H((base/(k+'-funnel.json')).read_bytes()) and a['valid'] and a['timeouts_actor_rival']==[0,0] and a['self_hits']==a['enemy_self_hits']==a['pre_damage_windows']==0,'complete strict actual own-rival outcome')
        tape=read(base/(k+'-tape.json'));fn=read(base/(k+'-funnel.json'));need(len(tape)==len(fn)>0 and all(0<=v<=100 and math.isfinite(v) for x in fn for v in x['ms']),'actual two-clock record')
        z['wins']+=a['score']==100;z['losses']+=a['score']==0;z['draws']+=a['score']==50;z['shots']+=a['shots'];z['hits']+=a['hits'];z['windows']+=a['fire_windows']
    need(keys=={(i,s) for i in maps for s in (0,1)},'full paired denominator');return dict(z)
def run(root,manifest,parent):
    root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R123R124R125TemperatureSchedule' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
    r=read(f['temp_reg']);audit=read(f['temp_ind']);need(audit['registration_sha']==h('temp_reg') and audit['checkpoint_sha']==r['checkpoint_sha'] and audit['neutral_preflight_candidate_checks']==120 and audit['neutral_positive_seat_roots']==8 and h('temp_preflight')==r['preflight_sha'] and len(r['plans'])==len(audit['results'])==8 and not r['source']['dirty'],'actual paired temperature source')
    ag=collections.defaultdict(collections.Counter)
    for j,(p,a) in enumerate(zip(r['plans'],audit['results'])):
        d=f['temp_reg'].parent/str(j);z=read(d/'report.json');t=read(d/'trace.json');mode='high' if p['early_temperature']==.75 else 'low'
        need(t['plan']==p and t['source']==r['source'] and p['early_temp_boundary']==120 and p['behavior_temp']==.15 and p['hint_mix']==.2 and p['budget']==16 and p['depth']==2 and a['tick']==z['ticks'] and a['terminal_sha']==z['terminal_sha'] and a['points']==z['points'] and a['labels']['rows']==z['rows'],'actual full paired temperature tape')
        for name,sha in z['sha256'].items():need(H((d/name).read_bytes())==sha,'actual temperature artifact')
        need(a['storm']==a['own_damage']==[0,0] and not a['ambiguity'] and len(a['events'])==sum(a['shots'])==z['emitted_total'] and a['strict_window']==z['strict_preinjury']['fire_windows'] and a['strict_requests']==z['strict_preinjury']['fire_requests'] and a['strict_battle_rows']==z['strict_preinjury']['rows'],'actual preinjury event accounting')
        g=ag[mode];g['rows']+=z['rows'];g['shots']+=z['emitted_total'];g['over100']+=z['over100'];g['roots']+=z['roots'];g['physical_prior_hits']+=a['physical_before_injury_hits'];g['physical_prior_shots']+=a['physical_before_injury_shots'];g['strict_windows']+=a['strict_window'];g['strict_nonhint']+=a['strict_nonhint'];g['strict_battle_rows']+=a['strict_battle_rows'];g['maps_with_prior_window']+=a['strict_window']>0
    for a,b in zip(r['plans'][::2],r['plans'][1::2]):need({k:v for k,v in a.items() if k!='early_temperature'}=={k:v for k,v in b.items() if k!='early_temperature'},'paired only temperature')
    need([ag[k]['physical_prior_hits'] for k in ('low','high')]==[1,5] and [ag[k]['physical_prior_shots'] for k in ('low','high')]==[1,5] and [ag[k]['strict_nonhint'] for k in ('low','high')]==[0,14] and [ag[k]['rows'] for k in ('low','high')]==[228,242] and [ag[k]['shots'] for k in ('low','high')]==[32,30],'actual new early opportunities')
    # R124 same warm/default source with official boolean only.
    tr=read(f['switch_reg']);trr=read(f['switch_train']);ev=read(f['switch_eval']);rp=read(f['switch_replay']);old=read(f['old_reg']);d=f['switch_reg'].parent;orig=root/'r119-fit'
    need(trr['registration_sha']==h('switch_reg')==ev['registration_sha'] and ev['train_report_sha']==h('switch_train') and tr['source']==trr['source']==ev['source']==rp['source'] and not tr['source']['dirty'] and trr['stats_sha']==h('switch_steps') and trr['trained_sha']==h('switch_weights') and trr['first_batch_exact_losses_and_head_gradient'] and trr['samples']==4608 and trr['steps']==576 and len(trr['negative_restore'])==3,'real original schedule update')
    for k,sha in tr['references'].items():need(H((orig/k).read_bytes())==sha,'matched old data source')
    need(trr['warm_wd']==trr['no_warmup_wd'] and all(abs(a*20-b)<1e-14 for a,b in zip(trr['warm_lr'],trr['no_warmup_lr'])) and trr['clipped']==0 and trr['max_preclip']<trr['clip_cap'],'actual original-only LR difference')
    old_steps=[json.loads(x) for x in (orig/'pvt/steps.jsonl').read_text().splitlines()];new_steps=[json.loads(x) for x in f['switch_steps'].read_text().splitlines()]
    need(len(old_steps)==len(new_steps)==576,'real optimizer update count')
    for a,b in zip(old_steps,new_steps):
        need(all(a[k]==b[k] for k in ('step','game','rows','samples','lookahead_counter','fire_target_rows')) and b['research_lr']==trr['no_warmup_lr'] and b['research_wd']==trr['warm_wd'] and b['research_clip_cap']==trr['clip_cap'] and b['research_preclip_norm']<=trr['clip_cap'] and math.isfinite(b['loss_sum']),'exact original schedule and matched rows')
    need(ev['warm_baseline']['first_damage_ticks']==ev['no_warmup']['first_damage_ticks'],'actual same first-damage timing')
    need(sum(x['fire_target_rows'] for x in new_steps)==969 and ev['warm_baseline']['wins']==0 and ev['no_warmup']['wins']==2 and ev['no_warmup']['shots']==10 and ev['warm_baseline']['shots']==5 and ev['no_warmup']['pre_damage_windows']==0 and rp['original_replay_complete'],'actual old seen-map contrast')
    winners=[z for z in rp['rows'] if z['no-warm']['score']==100]
    need({z['key'] for z in winners}=={'0-1','2-1'} and all(z['no-warm']['final_hp']==[0.,0.] and z['no-warm']['storm']==[0,0] for z in winners),'double-death ranking wins only')
    oldmaps={z['index']:z['map_sha256'] for z in read(f['old_maps'])}
    local=full_local(d/'eval',ev['facts'],oldmaps,trr['trained_sha'],tr['source'])
    pre=read(f['transfer_reg']);res=read(f['transfer_report']);maps={z['index']:z['map_sha256'] for z in read(f['transfer_maps'])};md=f['transfer_reg'].parent
    need(pre['map_sha']==h('transfer_maps') and res['registration_sha']==h('transfer_reg') and pre['prior_train_report_sha']==h('switch_train') and pre['prior_eval_report_sha']==h('switch_eval') and pre['source']==res['source'] and len(maps)==4 and not (set(maps.values())&set(oldmaps.values())),'new paired actual transfer')
    transfer={k:full_local(md/k,res['facts'][k],maps,pre['model_info'][k][0],pre['source']) for k in ('warm','no-warm')}
    need(res['summary']['warm']['first_damage_ticks']==res['summary']['no-warm']['first_damage_ticks'],'new-map actual first-damage timing unchanged')
    wins=[x for x in res['facts']['no-warm'] if x['score']==100]
    need(len(wins)==1 and wins[0]['index']==3 and wins[0]['seat']==1 and wins[0]['active_clean_win'] and wins[0]['prep_hp']==[3.,4.] and wins[0]['final_hp']==[0.,2.] and wins[0]['storm']==[0,0] and wins[0]['hits']==3 and wins[0]['first_damage']==100,'one new independent actual surviving active win')
    # R125 separate matched temperature-source learner experiment.
    reg=read(f['learn_reg']);base=f['learn_reg'].parent;maps={z['index']:z['map_sha256'] for z in read(f['learn_maps'])};need(reg['holdouts_sha']==h('learn_maps') and reg['batches']==960 and reg['batch']==8 and reg['per_game_batches']==96 and len(maps)==4 and not reg['source']['dirty'],'actual fixed learner setup')
    fit={};orders={}
    for arm in ('low','high'):
        p=base/arm;rr=reg['arms'][arm];report=read(p/'report.json');order=read(base/(arm+'-order.json'));orders[arm]=order;flags=[];cover=collections.defaultdict(set);batches=collections.Counter()
        need(rr['order_sha']==H((base/(arm+'-order.json')).read_bytes()) and len(order)==960 and len(rr['corpus'])==10 and report['registration_sha']==h('learn_reg') and report['source']==reg['source'] and report['samples']==7680 and report['steps']==960 and report['trained_sha']==H((p/'trained.ckpt').read_bytes()) and report['stats_sha']==H((p/'steps.jsonl').read_bytes()),'actual two source comparison learners')
        for x in rr['corpus']:
            q=root/x['path'];n=x['rows']
            for name,sha in x['files'].items():need(H((q/name).read_bytes())==sha,'original actual source row bytes')
            z=numeric(q/'learner-view.npz','target_int16',(n,37),'<i2','h');flags.append([any(is_fire(a) and v>0 for a,v in enumerate(y)) for y in z])
        steps=[json.loads(line) for line in (p/'steps.jsonl').read_text().splitlines()];need(len(steps)==960,'actual update count')
        for j,(u,(g,ids)) in enumerate(zip(steps,order)):
            need(u['step']==j and u['game']==g and u['rows']==ids and u['samples']==8*(j+1) and len(ids)==8 and all(0<=z<len(flags[g]) for z in ids) and u['fire_target_rows']==sum(flags[g][k] for k in ids) and abs(.93*u['policy_loss_sum']+.6*u['value_loss_sum']+.6*u['td_loss_sum']-u['loss_sum'])<.002,'actual original loss and order')
            cover[g].update(ids);batches[g]+=1
        need(all(cover[g]==set(range(len(flags[g]))) and batches[g]==96 for g in range(10)) and sum(z['fire_target_rows'] for z in steps)==report['fire_target_exposures'],'all genuine rows sampled')
        fit[arm]=dict(rows=sum(map(len,flags)),fire_exposures=report['fire_target_exposures'],trained_sha=report['trained_sha'],samples=report['samples'])
    need(reg['arms']['low']['corpus'][:6]==reg['arms']['high']['corpus'][:6] and all(a[0]==b[0] and (a[0]>=6 or a==b) for a,b in zip(orders['low'],orders['high'])),'fixed common source order')
    out={};tapes={}
    for arm in ('initial','low','high'):
        p=base/'eval'/arm;z=read(p/'report.json');md=reg['initial_sha'] if arm=='initial' else fit[arm]['trained_sha'];need(z['registration_sha']==h('learn_reg') and z['map_sha']==h('learn_maps') and z['model_sha']==md,'frozen new learner evaluation')
        out[arm]=full_local(p,z['facts'],maps,md,reg['source']);tapes[arm]={(q['index'],q['seat']):(q['tape_sha'],q['terminal_sha']) for q in z['facts']}
    need(tapes['low']==tapes['high'] and all(q['losses']==8 for q in out.values()) and [out[j]['shots'] for j in ('initial','low','high')]==[1,4,4] and [fit[j]['rows'] for j in ('low','high')]==[1278,1292] and [fit[j]['fire_exposures'] for j in ('low','high')]==[1880,1788],'actual source effect failed to transfer')
    return dict(schema='katatank-r123-r125-temperature-schedule-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(temperature={k:dict(v) for k,v in ag.items()},original_no_warmup=dict(steps=576,samples=4608,fire_exposures=969,old_seen_map_wins=2,old_seen_surviving_wins=0,new_map_transfer=transfer,new_map_surviving_wins=1,first_damage_unchanged=True,trained_sha=trr['trained_sha']),new_source_fit=fit,new_local_eval=out,identical_low_high_tapes=8,originality=dict(baby_role='not present',baby_action_labels=False)),scope='Original-C real two-seat early-temperature curriculum (not original Go turn mapping), single official no-warmup option real PVT experiment, one new active timed own-rival win with favorable initial type, and two genuine new-source warmup learners that produce identical all-loss development tapes. No Baby, no universal claim, no official promotion.',may_promote=False,open=[
        dict(id='PREINJURY_POLICY_ARGMAX',diagnosis='R123 high early temp creates real strict preinjury shots/hits1→5 and more alternative choices, but R125 same default warmup low/high complete public student tapes identical 8/8 and all lose.',acceptance='Complete exact source-by-original-warmup factorial with no other changes, actual same-map timed outcomes then independent transfer only if active gain. No fake supervision or cherry-picked wins.'),
        dict(id='REAL_NATIVE_WINS',diagnosis='Original no-lr-warmup R124 exact 20x LR improves current pure policy postinjury. Two old-game ranking wins are mutual death; one new development game is actual surviving active win, seven losses, initial type favorable. No Baby result yet.',acceptance='Original C and public-only policy replay; fixed new normal-size corner-start native Baby diagnostic, exact source/weights/attested isolation/fallback and two clocks; retain every invalid/key, do not certify deployment from one clean win.')
    ])
