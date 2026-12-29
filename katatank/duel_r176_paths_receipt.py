"""Actual old37 path interventions carried to complete natural terminals, not probe wins."""
import collections,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
SCHEMA='katatank-r171-r176-real-natural-path-contrasts-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R171R176RealNaturalPathContrasts' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 s160=read(f['r160_summary']);R=read(f['r174_registration']);old160={x['key']:x for x in s160['rows']};S=collections.defaultdict(dict)
 for n in (171,176):
  j=str(n);reg=read(f[j+'_registration']);z=read(f[j+'_summary']);a=read(f[j+'_audit']);selection=read(f[j+'_selection']);sel=read(f[j+'_selected'])
  need(not reg['source']['dirty'] and reg['source']==z['source']==a['source'] and z['registration_sha']==a['registration_sha']==h(j+'_registration') and a['summary_sha']==h(j+'_summary') and reg['checkpoint_sha']==h('model') and reg['r160_registration_sha']==h('r160_registration') and reg['r160_summary_sha']==h('r160_summary') and reg['source_selection_sha']==h(j+'_selection') and reg['selected_sha']==h(j+'_selected') and len(selection)==15 and reg['budget']==16 and reg['depth']==1 and reg['behavior_temperature']==.15 and reg['cpuct']==1.1,'actual fixed complete route source and all 15 root selection outcomes')
  for k,v in reg.get('bound_evidence',{}).items():need(H((root/k).read_bytes())==v,'all old response correction evidence binding')
  if n==171:need(reg['r173_report_sha']==h('r173_report') and reg['r173_registration_sha']==h('r173_registration') and reg['r173_scope_sha']==h('r173_scope') and len(sel)==1,'only existing transfer after actual R173 semantics')
  else:need(len(sel)==6 and rkeys(sel)=={5,6,14,15} and reg['bound_evidence']['r174-motion/audit-45.json']==h('r174_audit'),'only corrected actual old37 new windows, all paths retained')
  Z={x['key']:x for x in (z['rows'] if n==171 else z['receipts'])};I={x['key']:x for x in a['facts']};expected=2 if n==171 else 10
  need(len(Z)==len(I)==len(reg['keys'])==expected and set(Z)==set(I)==set(range(expected)),'all fixed natural arms no selection')
  T=collections.Counter();arms=collections.defaultdict(collections.Counter);control={};paths={}
  for k in range(expected):
   plan=reg['keys'][k];rk=plan['root'];arm=plan['arm'];tag=f'{k:02d}-{rk}-{arm}';d=f[j+'_registration'].parent/tag;w=Z[k];y=I[k];q=read(d/'receipt.json');end=read(d/'natural-terminal.json');h0=q['hero'];N=q['roots'];learner=d/'learner.npz'
   need(q['plan']==plan and q['key']==y['key']==k and q['registration_sha']==h(j+'_registration') and q['source']==reg['source'] and q['root']==y['root']==rk and y['arm']==arm and q['hero']==y['hero'] and H((d/'receipt.json').read_bytes())==w['receipt_sha']==y['receipt_sha'] and end==q['end']==y['end'] and N==y['roots']==end['roots'] and q['actual_seat_visits']==y['visits']==N*16 and q['edges_replayed']==y['edges'] and q['learner_sha']==y['learner_sha']==H(learner.read_bytes()) and q['td_sha']==y['td_sha']==H((d/'td.npy').read_bytes()) and not q['learner_admission'],'actual full provenance and natural original C terminal, no direct admission')
   selected=sel[0 if n==171 else plan['candidate_index']];cand=selected['candidate'];root0=selected['root'];need(root0['key']==rk and root0['seat']==h0 and root0['native']==y['first_root']['before_sha'],'actual registered historical start and matched hero')
   vis=numeric(learner,'search_visits',(N,97),'<i4','i');legal=numeric(learner,'legal',(N,97),'|b1','?');targets=numeric(learner,'target_int16',(N,97),'<i2','h');chosen=numeric(learner,'chosen',(N,),'<i2','h');executed=numeric(learner,'executed_action',(N,),'<i2','h')
   events=[];shots=[0,0];clocks=[0,0];edges=0;forced=0;pre=None
   for row in range(N):
    x=read(d/(str(row)+'.json'));need(x['row_sha']==H((d/(str(row)+'.npz')).read_bytes()) and x['execution']['original_sample']==x['behavior']['chosen']==chosen[row] and x['execution']['executed']==executed[row] and legal[row][chosen[row]] and legal[row][executed[row]],'actual row and separate behavior sample/execution')
    c=collections.Counter()
    for aa,v in x['joint']:need(aa[1-h0]==-1 and v>0,'no invented opponent policy');c[aa[h0]]+=v
    need(sum(c.values())==16 and tuple(c[i] for i in range(97))==vis[row] and all(v>=0 and (legal[row][i] or v==0) for i,v in enumerate(vis[row])) and all(v>=0 and (legal[row][i] or v==0) for i,v in enumerate(targets[row])) and sum(targets[row])>0,'actual 16 real policy visits and legal target only')
    if pre is not None:need(x['before_sha']==pre,'full natural continuation chain')
    pre=x['after_sha'];events+=x['events'];shots=[v+w0 for v,w0 in zip(shots,x['emitted'])];edges+=len(x['edges']);clocks[0]+=x.get('total_teacher_ms',x['search_ms'])>100;clocks[1]+=x['response_ms']>100
    if x['intervention']['mode']=='forced_step':
     step=cand['steps'][forced];forced+=1;ck=x['intervention']['check']
     need(arm=='B-path' and all(ck[i] for i in ('state_ok','mask_ok','response_ok','cert_ok')) and x['intervention']['after_matches'] and step['start_sha']==x['before_sha'] and step['end_sha']==x['after_sha'] and step['action']==executed[row] and c[executed[row]]>0 and step['r160_response_at_registration']==ck['response'],'actual legal, genuinely visited registered route, real old37 response and child bytes')
   need(pre==end['state_sha'] and events==q['events'] and [sum(e['owner']==k and e['victim']!=k for e in events) for k in (0,1)]==q['hits']==y['hits'] and [sum(e['owner']==e['victim']==k for e in events) for k in (0,1)]==q['selfhits']==y['selfhits'] and shots==q['shots']==y['shots'] and edges==q['edges_replayed'] and forced==q['forced_steps_executed'] and clocks==[q['teacher_over100'],q['response_over100']]==[y['teacher_over100'],y['response_over100']] and q['strict_valid']==y['valid']==False and q['selfhits']==y['selfhits']==[0,0] and end['storm']==[0,0],'complete actual clock and hit/safety evidence, every game teacher-invalid')
   score=end['points'][h0];A=arms[arm];A.update(games=1,roots=N,visits=16*N,edges=edges,forced=forced,teacher_over100=clocks[0],response_over100=clocks[1],wins=score==100,losses=score==0,active=q['active_clean_offline_win'],shots=shots[h0],hits=q['hits'][h0],preinjury_windows=q['preinjury_windows'])
   T.update(roots=N,visits=16*N,edges=edges,teacher_over100=clocks[0],response_over100=clocks[1],frames=y['frames'])
   if arm=='A-original':
    need(forced==0 and not q['path_completed'] and not q['path_mismatch'] and score==0 and q['shots'][h0]==0 and old160[rk]['key']==rk and all(end[k]==read(next(f['r160_registration'].parent.glob(f'{rk:02d}-*'))/'natural-terminal.json')[k] for k in ('state_sha','points','hp','tick','types','storm')),'reproduce original failed historical natural terminal exactly')
    control[rk]=q
   else:
    need(forced==len(cand['steps']) and q['path_completed'] and not q['path_mismatch'],'complete entire fixed path before natural original continuation')
    paths[rk,plan.get('path_id',0)]=q
  need(dict(T)==a['totals'] and len(control)==(1 if n==171 else 4) and len(paths)==(1 if n==171 else 6),'all independent actual search/clock/frame totals, paired controls')
  pairs=[]
  for (k,pi),q in sorted(paths.items()):
   c=control[k];h0=q['hero'];need(c['hero']==h0,'same original seat');pairs.append(dict(root=k,path_id=pi,scores=[c['end']['points'][h0],q['end']['points'][h0]],hp=[c['end']['hp'],q['end']['hp']],active=q['active_clean_offline_win']))
  if n==171:need(pairs[0]['scores']==[0,0] and pairs[0]['hp']==[[4,0],[3,0]] and T['roots']==16 and T['visits']==256 and T['edges']==137,'existing exchange improves hit but not outcome')
  else:need(T['roots']==107 and T['visits']==1712 and T['edges']==863 and T['teacher_over100']==92 and arms['B-path']['forced']==23 and arms['B-path']['shots']==arms['B-path']['hits']==16 and arms['B-path']['wins']==arms['B-path']['active']==2 and [(p['root'],p['path_id']) for p in pairs if p['active']]==[(14,0),(15,1)] and all(p['scores']==[0,100] and max(p['hp'][1])==4 and min(p['hp'][1])==0 for p in pairs if p['active']) and {(s['root']['index']) for s in sel if s['root']['key'] in (14,15)}=={7},'two true new active terminal contrasts on same historical map swapped seats, strict zero')
  S[j]=dict(totals=dict(T),arms={k:dict(v) for k,v in arms.items()},pairs=pairs)
 return dict(schema='katatank-r171-r176-real-natural-path-contrast-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(rounds=dict(S),strict_valid=0,distinct_new_winning_historical_maps=1,known_new_positive_roots=[14,15]),scope='R171 complete old37 same existing-contact trade paired natural failures; R176 all four old37 historical failed starts and six distinct corrected finite-path interventions. Independent full original C, actual raw response renewed, own frozen NN prior, original PVT/TD and execution all checked; two real survivor direct active wins on the same old synthetic map opposite seats, not new ordinary games. 16+107 actual roots and 256+1712 true visits; all12 teacher-invalid, no Baby or official strength. Additional natural outcome diversity, not direct learner admission or independent new maps.',may_promote=False,open=[dict(id='STATE_CONDITIONED_POLICY_FEATURES',diagnosis='R171 local existing contact exchange reduces enemy terminal HP but still loss. R176 corrected four A/six path B actual natural results: two new genuine active survivor wins, all other paths/controls lose. New wins same historical map and both teacher-invalid; original sampled policy can disagree with true path execution.',acceptance='Use all four frozen roots and predeclared candidate first-action/path subset, real complete natural terminal rollout backup vs matched actual short-NN Q, original visited support/PUCT-LCB labels kept distinct from forced execution and terminal outcome. Actual 16 visits per root rather than artificial chosen-path counts, retain complete failed branches, route mismatch, clocks, and correlations. Only after independent rederivation and diverse actual held ordinary transfer consider new original learner.')])
def rkeys(rows):return {v['root']['key'] for v in rows}
