"""Real finite value ordering evidence and paired natural terminal intervention."""
import ast,collections,io,json,math,struct,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
SCHEMA='katatank-r154-r156-real-value-contrast-v1'
def raw(pack,name,shape,dtype,width):
 with zipfile.ZipFile(pack) as z:
  q=z.getinfo(name+'.npy');need(0<q.file_size<=20_000_000,'unexpected saved shape byte limit');f=io.BytesIO(z.read(q))
 need(f.read(8)==b'\x93NUMPY\x01\x00','npy magic');n=struct.unpack('<H',f.read(2))[0];need(n<4096 and ast.literal_eval(f.read(n).decode().strip())==dict(descr=dtype,fortran_order=False,shape=shape),'exact saved NPY header');b=f.read();need(len(b)==math.prod(shape)*width,'complete saved raw array');return b
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R154R156ActualValueEvidence' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 I=read(f['r154_ind']);need(I['checkpoint_sha']==h('grid_model') and I['actual_actions_A_equal_original_R150'] and I['actual_action_differences_AB']==[0] and I['all_original_behavior_AB_equal'] and I['all_joint_counts_AB_equal'],'independent exact paired execution scope')
 A=[]
 for i,k in enumerate(('r154a','r154b')):
  r=read(f[k+'_reg']);z=read(f[k+'_receipt']);x=I['results'][i];d=f[k+'_receipt'].parent;need(not r['source']['dirty'] and r['source']==z['source']==x['source'] and z['registration_sha']==x['registration_sha']==h(k+'_reg') and x['end']==z['end']==read(d/'natural-terminal.json') and z['learner_sha']==x['learner_sha']==H((d/'learner.npz').read_bytes()) and z['td_sha']==x['td_sha']==H((d/'td.npy').read_bytes()),'all actual complete original-C continuation and raw rows')
  need(z['end']['points']==[0.,100.] and z['roots']==x['roots']==8 and z['actual_seat_visits']==x['visits']==128 and z['edges_replayed']==x['edges_replayed']==59 and z['short_eligible_total']==z['actual_forced_short_visits']==x['eligible_total']==x['forced_total']==25 and z['short_truncated']==0 and z['new_fire_visits']==22 and z['teacher_over100']==x['teacher_over100']==8 and not z['learner_admission'],'full true search visits, original sampled vs experimental execution not learner admission')
  need(x['shots']==z['shots']==[i,2] and x['hits']==z['hits']==[i,3] and x['selfhits']==z['selfhits']==[0,0] and z['actual_selected_fire']==i,'one actual safe hit B, none A');A.append(z)
 need(I['array_equal_AB']['target_int16'] and I['array_equal_AB']['target_normalized'] and I['array_equal_AB']['chosen'] and not I['array_equal_AB']['root_wl'] and not I['array_equal_AB']['TD'] and I['td_max_abs_diff']>0 and A[0]['end']['hp']==[0.,4.] and A[1]['end']['hp']==[0.,3.] and A[0]['end']['tick']==A[1]['end']['tick']==963,'actual changed terminal HP and value labels despite equal policy')
 v=read(f['r155_report']);d=read(f['r155_delta']);a=read(f['r155_ind']);need(v['source']==A[0]['source'] and v['registration_sha']==a['registration_sha']==h('r154a_reg') and v['receipt_sha']==h('r154a_receipt') and v['model_sha']==h('grid_model') and d['report_sha']==a['source_report_sha']==h('r155_report') and d['branch_sha']==a['stored_feature_sha']==h('r155_arrays') and a['paired_features_report_sha']==h('r155_delta'),'frozen original value-head diagnostic, separate physical audit')
 p=f['r155_arrays'];ids=numeric(p,'root',(81,),'<i8','q');acts=numeric(p,'action',(81,),'<i8','q');idx={(i,j):k for k,(i,j) in enumerate(zip(ids,acts))};need(len(idx)==81,'actual unique real branch child features');sp=raw(p,'spatial',(81,2,40,19,19),'<f4',4);g=raw(p,'global_input',(81,2,143),'<f4',4);legal=raw(p,'legal',(81,2,97),'|b1',1);pr=raw(p,'value_probs',(81,2,3),'<f4',4);cell=raw(p,'cell',(81,2),'<i8',8);prep=raw(p,'prep',(81,2),'|b1',1)
 def row(b,i,n):return b[i*2*n:i*2*n+n]
 O={(p['root'],p['fire']['action'],p['no_fire']['action']):p for p in a['pairs']};S={(p['tick'],p['fire'],p['no_fire']):p for p in d['all_pairs']};C=collections.Counter();M=[]
 for rootv in v['roots']:
  for pair in rootv['pairs']:
   i=rootv['root'];f0=pair['fire_id'];n0=pair['no_fire_id'];fidx=idx[i,f0];nidx=idx[i,n0];q=O[i,f0,n0];h0=S[rootv['tick'],f0,n0]
   need(q['fire']['state']==pair['fire']['state'] and q['no_fire']['state']==pair['no_fire']['state'] and q['fire']['hp']==pair['fire']['hp'] and q['no_fire']['hp']==pair['no_fire']['hp'] and q['fire']['emitted'][0]==1 and q['no_fire']['emitted'][0]==0 and q['fire']['emitted'][1]==q['no_fire']['emitted'][1] and pair['enemy_hp_delta']==-1 and pair['own_hp_delta']==0,'independent actual original C same-motion fire/off child')
   fg=struct.unpack('<143f',row(g,fidx,143*4));ng=struct.unpack('<143f',row(g,nidx,143*4));need([j for j,(x,y) in enumerate(zip(fg,ng)) if x!=y]==[42] and h0['global_diff']==[42] and math.isclose(ng[42]-fg[42],.1,abs_tol=1e-7) and row(sp,fidx,40*19*19*4)==row(sp,nidx,40*19*19*4) and row(legal,fidx,97)==row(legal,nidx,97) and row(cell,fidx,8)==row(cell,nidx,8) and row(prep,fidx,1)==row(prep,nidx,1),'actual only enemy HP scalar differs, no feature alias or geometry explanation')
   fp=struct.unpack('<3f',row(pr,fidx,12));np=struct.unpack('<3f',row(pr,nidx,12));delta=(fp[0]-fp[1])-(np[0]-np[1])
   need(math.isclose(delta,pair['own_nn_wl_delta'],abs_tol=1e-7) and math.isclose(delta,h0['nn_wl_delta'],abs_tol=1e-7) and delta<0,'actual frozen NN win-loss direction, not true optimal value proof')
   C.update(pairs=1,nn_lower=1,terminal=int(q['terminal_pair']),nonterminal=int(not q['terminal_pair']),actual_backed_lower=int(pair['own_backed_wl_delta']<0));M.append(delta)
 need(C==dict(pairs=25,nn_lower=25,terminal=4,nonterminal=21,actual_backed_lower=21) and len(O)==len(S)==25,'exact all actual pair scopes, last four true terminal both loss')
 r=read(f['r156_reg']);a=read(f['r156_ind']);s=read(f['r156_sum']);need(not r['source']['dirty'] and r['source']==s['source']==a['source'] and s['registration_sha']==a['registration_sha']==h('r156_reg') and a['summary_sha']==h('r156_sum') and a['model_fp']==r['model_fp'],'exact original fresh grid course source and independent full replay')
 facts=[];T=collections.Counter();B=f['r156_reg'].parent
 for x in a['facts']:
  i=x['pair'];k=x['arm'];b=B/f'{i}-{k}';z=read(b/'receipt.json');e=read(b/'natural-terminal.json');N=x['rows'];n=x['roots'];p=b/'learner.npz'
  need(z['registration_sha']==h('r156_reg') and z['source']==r['source'] and z['end']==e==x['end'] and z['rows']==N==2*n and z['roots']==n and z['learner_sha']==x['learner_sha']==H(p.read_bytes()) and z['td_sha']==x['td_sha']==H((b/'td.npy').read_bytes()) and x['receipt_sha']==H((b/'receipt.json').read_bytes()) and not z['learner_admission'],'all actual natural complete raw paired course evidence')
  rawv=numeric(p,'search_visits',(N,97),'<i4','i');legal=numeric(p,'legal',(N,97),'|b1','?');off=numeric(p,'root_joint_offsets',(n+1,),'<i8','q');acts=numeric(p,'root_joint_actions',(off[-1],2),'<i2','h');cnt=numeric(p,'root_joint_counts',(off[-1],),'<i4','i');chosen=numeric(p,'chosen',(N,),'<i8','q');executed=numeric(p,'executed_action',(N,),'<i8','q');joint=numeric(p,'joint_replay',(n,2),'<i2','h');clock=0;E=0;forks=[]
  for j in range(n):
   q=read(b/(str(j)+'.json'));need(q['row_sha']==H((b/(str(j)+'.npz')).read_bytes()) and q['actual_joint_indices']==list(joint[j])==list(executed[2*j:2*j+2]) and q['sampled_joint']==list(chosen[2*j:2*j+2]),'original sampled and actual executed separate')
   lo,hi=off[j:j+2];need(sum(cnt[lo:hi])==8 and lo<hi and len(q['joint'])==hi-lo,'actual joint root counts')
   cc=[collections.Counter(),collections.Counter()]
   for pair,num in zip(acts[lo:hi],cnt[lo:hi]):
    need(num>0 and all(legal[2*j+s][k] for s,k in enumerate(pair)),'actual legal visited joint')
    for t0,k0 in enumerate(pair):cc[t0][k0]+=num
   need(all(tuple(cc[t][k] for k in range(97))==rawv[2*j+t] for t in (0,1)) and all(legal[2*j+t][chosen[2*j+t]] and legal[2*j+t][executed[2*j+t]] for t in (0,1)),'real own seat marginal and legal true behavior')
   if q['paired_fork'] is not None:
    w=q['paired_fork'];hero=x['hero'];partner=w['opponent'];both=[]
    for change in ('off','on'):
     seq=[None,None];seq[hero]=w[change];seq[1-hero]=partner;both.append(tuple(seq))
    need(all(seq in acts[lo:hi] for seq in both) and tuple(joint[j])==both[int(x['arm']=='on')],'both experimental alternative actual joint edges')
    forks.append(w)
   else:need(q['sampled_joint']==q['actual_joint_indices'],'no later intervention')
   clock+=q['teacher_ms']>100;E+=len(q['edges'])
  need(len(forks)==1 and forks[0]==z['fork'] and clock==z['teacher_over100']==x['teacher_over100'] and E==x['edges']==z['edges_replayed'] and x['selfhits']==[0,0] and e['storm']==[0,0],'all true course clocks and one explicit initial intervention')
  T.update(games=1,roots=n,rows=N,joint_visits=n*8,edges_replayed=E,teacher_over100=clock);facts.append(dict(pair=i,arm=x['arm'],hero=x['hero'],end=e,shots=x['shots'],hits=x['hits']))
 need(T=={k:a['totals'][k] for k in T} and T==dict(games=8,roots=185,rows=370,joint_visits=1480,edges_replayed=300,teacher_over100=20),'all complete pair course exact bounds')
 scores=[x['off_on_score'] for x in a['pairs']];wins=[x['net_active_winner'] for x in a['pairs']]
 need(scores==[[0,0],[0,50],[0,0],[100,100]] and wins==[[False,False],[False,False],[False,False],[True,True]] and len(s['pairs'])==4 and all(x['fork_labels_equal'] for x in a['pairs']),'actual one genuine ranking difference by mutual death, no new surviving active win')
 return dict(schema='katatank-r154-r156-real-value-contrast-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(force_short_true_visits=25,orig_act_fire=0,paired_execution_act_fire=1,paired_execution_hit=1,paired_execution_win=0,independent_value_pairs=dict(C),nn_delta_range=[min(M),max(M)],full_course=dict(T),course_scores=scores,net_active_wins=[1,1],actual_score_differing_pairs=1),scope='R154 forced visits and paired execution true original C complete historical two natural failures, actual policy targets equal but value/TD and state differ. R155 actual same-movement physical child pairs, one public scalar (enemy HP) changes and frozen nonterminal value rank direction inverted. Terminal cases both true loss; not a formal monotonic optimal value theorem. R156 all eight original C natural synthetic near games with explicit off-policy execution and real full target/TD proof; one true ranking-score improvement by mutual death, no new surviving active win. Not direct learner admission or official Baby result.',may_promote=False,open=[
 dict(id='ELIGIBLE_POLICY_FIRE',diagnosis='Real short-certificate coverage25 actual forced visits gives 22 fire visits vs3 but original LCB/behavior selects none and full game loses. Only same-motion short-certified already-visited execution creates1 real hit without new self harm; still loses. Original sampled action, policy labels and actual executed action must stay distinct.',acceptance='Use independently replayed complete own true natural games and original PVT/TD with explicitly audited behavior scope. No fabricated action labels or HP reward. Test value/behavior and full active outcomes on new ordinary maps, no promotion from one conditional hit.'),
 dict(id='STATE_CONDITIONED_POLICY_FEATURES',diagnosis='25 actual paired children all decrease enemy HP1 with own HP unchanged, only global feature42 differs. Frozen NN WL decreases each, 21 nonterminal backed values decrease; last4 terminal backed true losses. R156 eight complete natural course trajectories, one true 0→50 terminal score contrast by mutual death, no new sole win.',acceptance='Train complete independently validated all paired course rows with actual terminal and original TD, compare full original PVT against explicit original value/TD loss diagnostic under equal fixed schedule; do not use artificial HP reward or train on the held diagnostic pairs. Evaluate actual historical counterfactual value direction then independent new ordinary raw-response strength. A corrected local ranking is not a full win.')
 ])
