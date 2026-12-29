"""Actual natural single-seat PVT pipe with legal self-written raw response."""
import collections,json,struct,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_forked_training_receipt import totals
SCHEMA='katatank-r137-single-seat-natural-pvt-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R137ActualConditionedNaturalPVT' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r=read(f['registration']);auth=read(f['approval']);q=read(f['receipt']);t=read(f['training']);a=read(f['independent']);b=f['receipt'].parent
 need(auth['source_commit']==r['source']['commit']=='c1d3a54c691d3e2f3dfdc08fbe61eb7dd4e21264' and auth['registration_sha']==h('registration')==q['registration_sha'] and not r['source']['dirty'] and q['source']==r['source']==a['source'] and t['receipt_sha']==a['receipt_sha']==h('receipt') and r['checkpoint_sha']==h('init') and q['learner_file_sha']==h('learner') and q['td_file_sha']==h('td') and q['payload_sha']==a['payload_sha'],'actual independent fixed natural source and authorized separate receipt')
 n=q['rows'];need(n==a['rows']==23 and q['natural_terminal'] and q['end_tick']==a['tick']==91 and q['terminal_points']==a['points']==[0.0,100.0] and q['actual_shots']==a['shots']==[2,4] and a['hp']==[0,2] and a['storm']==[0,0] and a['disappeared']==6 and q['events']==a['events'],'actual full game loss no strength')
 p=f['learner'];raw=numeric(p,'search_visits',(n,37),'<i4','i');leg=numeric(p,'legal',(n,37),'|b1','?');tar=numeric(p,'target_int16',(n,37),'<i2','h');pr=numeric(p,'target_normalized',(n,37),'<f8','d');seat=numeric(p,'seat',(n,),'<i2','h');chosen=numeric(p,'chosen',(n,),'<i2','h');tick=numeric(p,'tick',(n,),'<i4','i');prep=numeric(p,'prep',(n,),'|b1','?')
 need(all(s==0 for s in seat) and tuple(tick)==tuple(range(0,92,4)) and sum(prep)==15 and len(q['refs'])==23,'only one real trained seat, exact prep through termination')
 nd=ed=offers=0;times=[];response=[]
 for i,ref in enumerate(q['refs']):
    d=b/'game';x=read(d/f'{i}.json')
    need(H((d/f'{i}.json').read_bytes())==ref['trace_sha'] and H((d/f'{i}.npz').read_bytes())==ref['row_sha'] and x['tick']==tick[i] and x['opponent_policy_target'] is None and x['actual_response']['response_source']==q['response_source'] and x['model_fp']==r['model_fp'],'no fabricated opponent label')
    count=collections.Counter()
    for act,v in x['joint']:
       need(len(act)==2 and act[1]==-1 and 0<=act[0]<37 and v>0 and leg[i][act[0]],'explicit deterministic conditioned opponent sentinel')
       count[act[0]]+=v
    need(tuple(count[j] for j in range(37))==raw[i] and sum(raw[i])==8 and leg[i][chosen[i]] and all(v>=0 and (leg[i][j] or v==0) for j,v in enumerate(tar[i])) and max(abs(v-u) for v,u in zip(pr[i],totals(tar[i])))<1e-10,'actual original policy target with no other seat')
    nd+=sum(raw[i]);ed+=len(x['edges']);offers+=len(x['offers']);times.append(x['teacher_search_ms']);response.append(x['responder_ms'])
 need(nd==a['visits']==184 and ed==a['edges']==q['edges_replayed']==73 and offers==a['public_offers']==47 and a['nonlattice_offers']==0 and sum(x>100 for x in times)==a['teacher_over100']==q['teacher_over100']==10 and sum(x>100 for x in response)==a['response_over100']==q['responder_over100']==0,'actual complete conditioned source, this particular game offers all lattice')
 rawtd=f['td'].read_bytes();need(rawtd[:8]==b'\x93NUMPY\x01\x00','actual td array format');off=10+struct.unpack('<H',rawtd[8:10])[0];need(H(rawtd[off:])==a['td_sha'],'independent C++ TD raw payload match')
 schedule=q['learner_schedule'];need(schedule==a['schedule'] and len(schedule)==t['real_steps']==6 and all(len(x)==8 and all(0<=j<n for j in x) for x in schedule) and len(set(sum(schedule,[])))==q['learner_bounded_unique_rows']==23 and sum(map(len,schedule))==t['samples']==48,'actual fixed learner schedule all unique rows covered')
 need(t['changed_model_tensors']==a['actual_changed']==35 and t['optimizer_slots']==a['actual_momentum_slots']==35 and t['fresh_fp']==a['old_fp']==r['model_fp'] and t['final_fp']==a['new_fp']!=t['fresh_fp'] and t['optimizer_after']==a['optimizer_sha']!=t['optimizer_before'] and h('checkpoint')==t['checkpoint_sha']==a['new_file_sha'],'independently loaded actual weight/optimizer update')
 need(set(t['negative'])==set(a['negative'])=={'feature','target','TD','wrong_order'} and all(t['negative'][k].startswith('ValueError:') and 'authorized verified receipt/row/TD/schedule required' in a['negative'][k] for k in t['negative']),'actual four negative training-bound controls')
 for i,x in enumerate(t['metrics']):
    need(x['samples']==8*(i+1) and x['lookahead_counter']==(i+1)%6 and abs(x['loss_sum']-.93*x['policy_loss_sum']-.6*x['value_loss_sum']-.6*x['td_loss_sum'])<1e-4 and x['research_lr']==[6e-5]*4+[3e-5]*2 and math.isfinite(x['research_preclip_norm']),'actual original loss and optimizer schedule')
 need(all(t['metrics'][0][k]==v for k,v in a['first_gradient_only'].items()),'independent first exact gradient, not claim independently repeated six optimizer steps')
 return dict(schema='katatank-r137-single-seat-natural-pvt-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(actual_rows=23,prep_rows=15,joint_root_visits=184,real_edges=73,opponent_public_offers=47,off_grid_in_this_full_game=0,teacher_over100=10,responder_over100=0,terminal_points=[0,100],actual_own_hits=2,actual_enemy_hits=4,self_hits=0,real_updates=6,samples=48,actual_changed_model=35,optimizer_slots=35,checkpoint_sha=t['checkpoint_sha']),scope='One complete synthetic near-start independent self-written raw responder virtual-game course, own original V3 mask and original PVT/TD only, no other-seat policy labels. All 23 actual roots/73 expanded original-C edges verified, six actual learner steps and independent first gradient/actual final checkpoint verified, no six independent optimizer reruns. This natural full game response offers were all on-lattice despite general interface supporting continuous; earlier separate finite proof only. Actual course lost and teacher has clock invalids; no Baby, no site or strength.',may_promote=False,open=[
    dict(id='NATIVE_OPPONENT_RESPONSE_COVERAGE',diagnosis='Actual single-seat conditioned original PVT/TD pipeline works through true prep and natural loss, 184 visits/73 real expansions, six original optimizer steps, no fabricated opponent policy. This full game all47 offers lattice, teacher10/23 over100, actual loss.',acceptance='Use the independent continuous response model on ordinary natural starts with real avoidance/action coverage and successful mixed positive/negative data; test actual learner generalization vs independent raw rival and later Baby. Keep finite off-grid proof separate and clock invalids; no deployment promotion.')
 ])
