"""Original conditioned eight-visit evasion short contrast; no natural win or TD admission."""
import collections,json,math,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r194-actual-evasion-short-pvt-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R194ActualEvasionShortPVT' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r,a,s,i,pr,roots=(read(f[k]) for k in ('reg','auth','summary','independent','prereg_independent','roots'))
 need(r['source']==i['source'] and r['source']['script_sha']==h('study_src') and s['registration_sha']==i['registration_sha']==a['registration_sha']==h('reg') and s['authorization_sha']==h('auth') and a['approved'] and i['summary_sha']==h('summary') and i['archive_sha']==h('archive') and i['independent_prereg_sha']==a['independent_sha']==h('prereg_independent') and a['r192_independent_sha']==h('prefire_independent'),'exact source, parent independent prereg and original full short archive')
 need(r['r191_registration_sha']==h('native_reg') and r['r192_report_sha']==h('prefire_report') and r['r192_aggregate_sha']==h('prefire_aggregate') and r['roots_sha']==h('roots') and r['fixtures_sha']==h('fixtures') and r['model']['sha']==h('model') and r['budget']==8 and r['depth']==1 and r['horizon']==8 and r['root_mix']==.2 and r['behavior_temperature']==.15 and r['cpuct']==1.1 and len(roots)==16 and len(r['keys'])==len(s['facts'])==len(i['facts'])==30,'same fixed16 original historical keys/15 paired short and exact original search schedule')
 need([x['key'] for x in roots if x['missing']]==['3-0'] and sum(not x['missing'] and x['reason']=='earliest_visible_enemy_bullet_in_fixed48_prefix' for x in roots)==6 and not s['gate_new_window_or_hit'],'missing no-injury invalid key retained; no natural escalation')
 rootmap={x['key']:x for x in roots};F={};A=collections.defaultdict(collections.Counter);allprop=[];seen=set();counts=collections.Counter();Fire=set(range(8,97,2))
 with zipfile.ZipFile(f['archive']) as z:
  p='r194-evasion-short/'
  need(H(z.read(p+'registration.json'))==h('reg') and H(z.read(p+'authorization.json'))==h('auth') and H(z.read(p+'summary.json'))==h('summary') and H(z.read(p+'roots.json'))==h('roots'),'exact archived prior and results')
  for key,w in zip(r['keys'],i['facts']):
   k=key['key'];arm=key['arm'];tag=k+'-'+arm;root0=rootmap[k];seat=root0['hero'];q=json.loads(z.read(p+tag+'/report.json'));sf=s['facts'][tag]
   need(k==w['key'] and arm==w['arm'] and tag not in seen and q['key']==key and q['registration_sha']==h('reg') and q['authorization_sha']==h('auth') and q['start_sha']==root0['native_sha'] and q['roots']==w['roots']==8 and q['visits']==w['visits']==64,'all actual same historical root and true finite eight by eight')
   seen.add(tag);seq=[];prev=q['start_sha'];events=[];shots=[0,0];C=collections.Counter(proposals=0,applied_prior=0,proposed_visit_roots=0,proposed_visits=0,proposed_sampled=0);first=None
   for j in range(8):
    rr=json.loads(z.read(p+tag+f'/{j}.json'));row=z.read(p+tag+f'/{j}.npz');need(H(row)==rr['row_sha']==q['row_shas'][j][1] and H(z.read(p+tag+f'/{j}.json'))==q['row_shas'][j][0] and rr['before_sha']==prev and rr['tick']==root0['tick']+4*j and rr['opponent_policy_target'] is None and sum(n for _,n in rr['joint'])==8 and all(act[1-seat]==-1 and n>0 for act,n in rr['joint']),'genuine conditioned PVT row, not opponent P or TD')
    prev=rr['after_sha'];seq.append((rr['actual_joint'],rr['before_sha'],rr['after_sha']));events+=rr['events'];shots=[a0+b0 for a0,b0 in zip(shots,rr['emitted'])]
    C.update(roots=1,visits=8,edges=len(rr['edges']),frames=len(rr['frames']),search_over100=int(rr['search_ms']>100),response_over100=int(rr['response_ms']>100))
    need(not rr['legal_fire'] and not rr['actual_joint'][seat].get('fire') and rr['behavior']['chosen']==rr['actual_index'],'actual sampled original behavior with zero own legal fire')
    e=rr['evasion'];old=e['original_prior'];new=e['applied_prior'];prop=e['info'].get('proposal');need(len(old)==len(new)==97 and all(abs(old[x]-new[x])<1e-8 for x in Fire) and abs(sum(old)-sum(new))<1e-6,'original masked total fire mass preserved')
    count=collections.Counter()
    for act,n in rr['joint']:count[act[seat]]+=n
    need(count[rr['actual_index']]>0,'actual sampled action has genuine root visits')
    if prop is not None:
     C['proposals']+=1;C['proposed_visit_roots']+=count[prop]>0;C['proposed_visits']+=count[prop];C['proposed_sampled']+=rr['actual_index']==prop
     allprop.append(dict(key=k,arm=arm,tick=rr['tick'],proposal=prop,chosen=rr['actual_index'],visits=count[prop],changed=e['changed']))
    if e['changed']:
     need(arm=='B' and prop is not None and prop not in Fire,'only genuine nonfire prior in variant')
     nf=sum(old[x] for x in range(7,97) if x not in Fire)
     need(all(abs(new[x]-(.8*old[x]+(.2*nf if x==prop else 0.)))<1e-6 for x in range(7,97) if x not in Fire),'exact frozen .2 mass redistribution, original PVT independent')
     C['applied_prior']+=1
    else:need(old==new,'unchanged prior arm')
    C['wall_frames']+=sum(t['wall_projection'][seat]>1e-8 for t in rr['frames'])
    if first is None and (rr['hp_after'][seat]<rr['hp_before'][seat] or any(x['victim']==seat for x in rr['events'])):first=rr['tick']
   need(prev==q['end_sha']==w['end_sha'] and shots==q['shots']==w['shots'] and events==q['events']==w['events'] and first==q['first_damage']==w['first_damage'] and q['terminal']==w['terminal'] and q['tick']==w['tick'],'actual original C endpoint, true suffix terminations distinguished')
   hit=[sum(x['owner']==j and x['victim']!=j for x in events) for j in (0,1)];selfhit=[sum(x['owner']==j and x['victim']==j for x in events)for j in (0,1)]
   need(hit==q['hits']==w['hits'] and selfhit==q['selfhits']==w['selfhits'] and hit[seat]==selfhit[seat]==shots[seat]==0 and C['edges']==w['edges'] and C['frames']==w['frames'] and C['search_over100']==q['over100'][0]==w['over100'][0] and C['response_over100']==q['over100'][1]==w['over100'][1],'actual all stored physical child edges, original observed clocks and damage')
   # Wall aggregate independently replayed in the independent report (stored frame summaries).
   need(C['wall_frames']==q['wall_frames'],'actual stored wall correction')
   counts.update(roots=C.pop('roots'),visits=C.pop('visits'),edges=C.pop('edges'),frames=C.pop('frames'))
   C.update(keys=1,roots=8,visits=64,windows=0,preinjury_windows=0,own_shots=0,own_hit=0,own_selfhit=0,enemy_hit=hit[1-seat],terminated_keys=int(q['terminal']),injured_keys=int(first is not None));A[arm].update(C);F[tag]=seq
 need(len(seen)==30 and counts==i['counts']==dict(roots=240,visits=1920,edges=709,frames=951) and allprop==i['all_proposals'] and sum(F[k+'-A']==F[k+'-B'] for k in rootmap if not rootmap[k]['missing'])==s['actions_identical']==s['states_identical']==i['identical_pairs']==12,'all actual original short counts and pair equality')
 for arm,v in A.items():need(dict(v)==s['arms'][arm]==i['arms'][arm],'actual local prior and hit aggregate independent')
 return dict(schema='katatank-r194-actual-evasion-short-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(registered_old_keys=16,missing_old_keys=1,actual_short_keys=30,natural_from_start=0,actual_suffix_terminations=3,independent_original_counts=dict(counts),arms={k:dict(v)for k,v in A.items()},identical_pairs=12),scope='Fixed15 actual seen historical roots×2, missing3-0 no injury invalid. Independent original C full 240 roots/709 stored edges/951 suffix frames, all own NN prior and original PVT/LCB/sample, no opponent policy target. B .2 nonfire only selected five genuine visits; enemy damage14→10, only difference 6-1 A true suffix death vs B eight-step no injury, not win. Three suffix terminations are not fresh natural full games. Both zero own window/shot/hit/selfhit, actual search107/108 late. No new full-game terminal TD/learner, no natural expansion or promotion, no Baby future actions.',may_promote=False,open=[dict(id='COURSE_REACH_BEFORE_INJURY',diagnosis='Local true evasion change saved one fixed eight-step suffix but no new legal shot/hit. Same geometry scans and safe suffix candidates did not create attack; current hard safety plus static training leaves zero windows.',acceptance='Stop repeating finite-only branches. Per new authorized direction actual original-KataGo full-length evolving model training with real cap-randomization, surprise/writer/window/optimizer chain, fresh own self + dynamic strong raw (only real owned-seat target) and independent new-map evaluation; actual full-game terminal targets only. Retain local evasion diagnostics without fabricated TD or claim victory.')])
