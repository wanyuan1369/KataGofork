"""Actual paired learner and legal responsive-course failures. Stdlib replay
of joint counts; the independent original-referee audit is a bound artifact.
"""
import collections,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_forked_training_receipt import totals
from katatank.duel_r114_recovery_receipt import course,aggregate
SCHEMA='katatank-r115-r116-actual-joint-and-response-v1'
def joint(f):
    reg=read(f['joint_reg']);su=read(f['joint_summary']);fit=read(f['joint_fit'])
    need(H(f['joint_checkpoint'].read_bytes())==fit['model_sha'] and fit['negative_restore'] and fit['before']!=fit['after'] and fit['samples']==48 and len(fit['steps'])==6,'real fitted weights')
    result=[]
    for i in range(2):
        base=f['joint_reg'].parent/str(i);rep=read(base/'report.json');trace=read(base/'trace.json');p=base/'learner-view.npz';z=su['actual_games'][i];n=rep['rows'];nr=n//2
        need(n==2*z['roots'] and rep==z['timing'] and trace['plan']==reg['plans'][i] and trace['source']==z['source'] and trace['learner_sha']==H(p.read_bytes()) and len(trace['root_trace'])==nr,'actual paired trace')
        for name,h in rep['sha256'].items():need(H((base/name).read_bytes())==h,'joint artifact changed')
        # Second actual generation flagged dirty due an untracked bundle.
        need(trace['source']['commit']==reg['source']['commit'] and trace['source']['tree']==reg['source']['tree'] and trace['source']['tracked_diff_sha256']==reg['source']['tracked_diff_sha256'],'tracked generation source changed')
        a=numeric(p,'chosen',(n,),'<i8','q');s=numeric(p,'seat',(n,),'<i8','q');t=numeric(p,'tick',(n,),'<i8','q');m=numeric(p,'legal',(n,37),'|b1','?');v=numeric(p,'search_visits',(n,37),'<i4','i');q=numeric(p,'target_int16',(n,37),'<i2','h');pr=numeric(p,'target_normalized',(n,37),'<f8','d');prep=numeric(p,'prep',(n,),'|b1','?');pairs=numeric(p,'joint_replay',(nr,2),'<i2','h');offs=numeric(p,'root_joint_offsets',(nr+1,),'<i8','q');edges=numeric(p,'root_joint_actions',(offs[-1],2),'<i2','h');counts=numeric(p,'root_joint_counts',(offs[-1],),'<i4','i')
        multi=changed=over=0
        for j,x in enumerate(trace['root_trace']):
            need(x['tick']==t[2*j]==t[2*j+1]==j*4 and x['root_call']==j and tuple(a[2*j:2*j+2])==pairs[j] and tuple(s[2*j:2*j+2])==(0,1),'true simultaneous pair')
            c=counts[offs[j]:offs[j+1]];e=edges[offs[j]:offs[j+1]]
            need(sum(c)==16 and all(y>0 for y in c),'actual root budget')
            for k in (0,1):
                row=2*j+k;vis=collections.Counter()
                for edge,num in zip(e,c):
                    need(0<=edge[k]<37 and m[row][edge[k]],'illegal joint edge');vis[edge[k]]+=num
                need(tuple(vis[a0] for a0 in range(37))==v[row] and m[row][a[row]] and a[row]==x['seats'][k]['chosen'] and all(not y or m[row][a0] for a0,y in enumerate(q[row])) and min(q[row])>=0,'paired real visits')
                need(max(abs(u-w) for u,w in zip(pr[row],totals(q[row])))<1e-12,'processed normalization')
                multi+=sum(u>0 for u in v[row])>1;changed+=max(abs(u-w) for u,w in zip(pr[row],totals(v[row])))>1e-8
            need(math.isfinite(x['actual_joint_ms']) and x['actual_joint_ms']>=0,'clock');over+=x['actual_joint_ms']>100
        need(multi==z['raw_multi'] and changed==z['processed_diff'] and over==rep['root_times_over100'] and sum(prep)==z['prep_rows']==30 and list(a0 for a0,b in zip(a,prep) if b)==rep['prep_choices'] and sum(counts)==z['joint_visit_sum']==16*nr,'joint row accounting')
        result.append(dict(game=i,rows=n,roots=nr,prep_rows=sum(prep),joint_visits=sum(counts),multi=multi,processed_changed=changed,over100=over,points=rep['points'],end_tick=rep['ticks'],source_dirty=z['source']['dirty']))
    need(sum(z['rows'] for z in result)==810 and sum(z['over100'] for z in result)==379,'fixed R115 denominator')
    for i,x in enumerate(fit['steps'],1):
        needed=('loss_sum','policy_loss_sum','value_loss_sum','td_loss_sum','player_soft_weighted_loss_sum','opponent_loss_sum','opponent_soft_weighted_loss_sum')
        need(all(math.isfinite(x[k]) for k in needed) and x['samples']==i*8 and x['lookahead_counter']==i%6 and x['game']==(i-1)%2 and len(set(x['rows']))==8 and all(0<=a<result[x['game']]['rows'] for a in x['rows']),'actual step sequence')
        total=.93*x['policy_loss_sum']+.6*x['value_loss_sum']+.6*x['td_loss_sum']+x['player_soft_weighted_loss_sum']+x['opponent_loss_sum']+x['opponent_soft_weighted_loss_sum']
        need(abs(total-x['loss_sum'])<.001 and all(g>0 for g in x['head_gradient_norm'][:4]) and x['head_gradient_norm'][4:]==[0.,0.],'actual original loss/head activity')
    need(all(x>0 for x in fit['changed_by_head'][:4]) and fit['changed_by_head'][4:]==[0,0] and len(fit['checks'])==2 and all(len(x['negative'])==3 and x['all_pairing'] and x['zero_illegal'] for x in fit['checks']),'real paired source and restore controls')
    return dict(games=result,learned_samples=48,steps=6,changed_by_head=fit['changed_by_head'],checkpoint=fit['model_sha'],strength_validated=False)
def response(f):
    reg=read(f['response_reg']);res=read(f['response_result']);i=read(f['response_ind']);mo=read(f['response_motion'])
    need(i['report_sha']==H(f['response_reg'].read_bytes()) and i['source']==reg['source']==mo['source'],'R116 source and independent bound')
    keys=[f"{v['index']}-{s}-{a}" for v in reg['maps'] for s in reg['seats'] for a in reg['modes']]
    rows=course(f['response_reg'].parent,keys);agg=aggregate(rows)
    need(len(rows)==8 and sum(x['td_rows'] for x in rows.values())==i['counts']['td_rows']==97 and i['counts']['rerun_initial_searches']==8,'all eight actual terminal roots')
    for x in i['facts']:
        k=f"{next(v['index'] for v in reg['maps'] if v['map_sha']==x['map'])}-{x['seat']}-{x['mode']}";r=rows[k]
        need(x['terminal'] and r['trace_sha']==x['trace_sha'] and r['labels_sha']==x['labels_sha'] and r['points']==x['points'] and r['td_rows']==x['td_rows'] and not x['pure_active_win'],'complete actual responsive outcome')
    for mode in ('baseline','contact'):
        for z in res[mode]:
            r=rows[z['key']];seat=int(z['key'].split('-')[1])
            need(z['points']==r['points'][seat] and z['roots']==r['roots']==z['own_over100'] and z['enemy_over100']==0 and z['shots']==r['emitted'] and z['hits']==len(r['hits']) and z['selfhits']==z['enemyself']==0 and z['storm']==[0,0] and z['preinjury_windows']==0,'actual result and no early window')
    need(agg['baseline']['loss']==4 and agg['baseline']['emitted']==8 and agg['contact']['loss']==2 and agg['contact']['draw']==2 and agg['contact']['emitted']==9 and len(res['baseline'])==len(res['contact'])==4,'fixed R116 no wins')
    return dict(aggregate=agg,active_wins=0,strict_wins=0,replayed_rows=97,root_reruns=8,preinjury_windows=0,all_first_windows_opponent_requested=all(z['opponent_first_window_requested'] for a in ('baseline','contact') for z in res[a]))
def run(root,manifest,parent):
    m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R115R116JointResponse' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(Path(root).resolve(),m);sh=read(f['shuffle_probe'])
    need(sh['official']=='16c74994afef323d2de715f671547410fe948504' and sh['random_cases']==4096 and sh['unchanged_default_checks']==3571 and len(sh['examples'])==8 and sh['corrupt_wrapper_checks']==2,'real new upstream executable probe')
    a,b=joint(f),response(f)
    return dict(schema='katatank-r115-r116-joint-response-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(joint=a,response=b,shuffle_source_probe={k:sh[k] for k in ('official','new_sha256','old_sha256','random_cases','unchanged_default_checks','corrupt_wrapper_checks')},originality=dict(baby_role='not present',baby_action_labels=False,parameter_origin='fresh own original V15 and original search, explicit public physics guide',archive_sources=m['archive_sources'])),scope='Prepared two-seat actual full own-search selfplay, 6 learner steps; independent responsive own-rival courses. Neither is a timed official match, no new native Baby result. Fixed original Go loss code called, action/grid/seat semantics adapted; no broad source equivalence approval.',may_promote=False,open=[
        dict(id='FULL_PREPARATION_AND_JOINT_TARGETS',diagnosis='R115 actual tick0 two-seat search and processed opponent hard/soft plus player soft backprop verified on two natural games; one untracked-source dirty flag and almost all root clocks late. Q/optimistic and other unported objectives remain explicit gaps.',acceptance='Generate diverse legal full preparation, genuine multiple action labels and active engagements from independent own joint teachers; complete source/tape/terminal/TD, fit and actual public-only paired evaluation. Do not fabricate conditional rival labels.'),
        dict(id='PREINJURY_ACTIVE_WINDOW',diagnosis='R116 lawful dynamic opponent prevents passive self-harm shortcut. Contact guide turns two losses into simultaneous-elimination draws; eight of eight never had a certified window strictly before first own injury; no victory.',acceptance='Fixed legal preparation/type controls from tick0, same responding rival and map seeds, recorded full terminal active wins, safety/first injury, and measured timing; separate teacher vs deployed outcome; do not merge solely on draws.')
    ])
