"""Offline conditional comparison only. Fit no weights. Never read holdout maps,
opponent internal data, or replay metadata as observations at play time.
Compare beam teacher's legally executed action to actual simultaneous root
visits and processed LCB targets of the unmodified parent policy.
"""
import argparse,json,collections,hashlib,time,tempfile
from pathlib import Path
from katatank.duel_integrated_selfplay import (np,torch,RootPriorContext,RootPriorConfig,RootPriorSimultaneousSearch,GraphTable,NetworkEvaluator,encode,identity,LCB_PROFILE,EXPERIMENT,snapshot,build_graph,build_node_stats,build_puct,build_fpu,build_selection,build_recompute,compile_at,load_checkpoint)
from katatank.nn_features import ACTIONS,FEATURE_SCHEMA,action_id
from katatank.duel_frontload_course import initial,native
def need(x,msg):
 if not x:raise ValueError(msg)
def H(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def file(p):return json.loads(p.read_bytes())
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);out=Path(a.out);out.mkdir(exist_ok=False);src=identity();c=Path(a.course);reg=file(c/'registration.json');model=Path(a.model)
 need(not src['dirty'] and FEATURE_SCHEMA=='katatank-public-subcell-v2' and src['fire_profile']=='locked-flight-2p-v3','require frozen source');need(H(model)==reg['base_sha']=='d51017619704236a5b78a80ece8188a45e739625f1c0178852c9309317398b6a' and H(c/'train-maps.json')==reg['train_file_sha'],'identity')
 maps=file(c/'train-maps.json');need(len(maps)==8 and set(reg['train'])=={x['map_sha256'] for x in maps},'train roster')
 p=dict(source=src,reg_sha=H(c/'registration.json'),training_maps_sha=H(c/'train-maps.json'),model_sha=H(model),budgets=[8,32],depth=2,temperature=1.1,noise=True,noise_mix=.25,total_alpha=10.83,cpuct=1.1,target=LCB_PROFILE,coverage=EXPERIMENT,selection='fixed first battle decision, first changed action, first requested fire (if present), across all 8 training geometries and both seats. Distinct roots deduplicated, multiple categories kept. Same root-noise seed for both budgets, not chosen by outcome or value. Complete executed teacher trajectory replayed to same terminal. No new games or learning. Never read registered holdout-map file.')
 write(out/'registration.json',p);e=NetworkEvaluator(load_checkpoint(str(model)).model.eval());facts=[];records=[];t0=time.monotonic()
 with tempfile.TemporaryDirectory() as tmp:
  d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
  for r in maps:
   i=r['index']
   for seat in (0,1):
    f=c/(str(i)+'-'+str(seat));rec=file(f/'report.json');meta=rec['teacher'];tf=f/'teacher.json';ff=f/'teacher-funnel.json';need(rec['map']==r['map_sha256'] and rec['seat']==seat and H(tf)==meta['tape_sha'] and H(ff)==meta['funnel_sha'],'course identity')
    dat=file(ff);tp=file(tf);need(len(dat)==len(tp) and all(z['tick']==tick for z,(tick,_) in zip(dat,tp)),'funnel binding')
    sel={};missing=[]
    for kind in ('first_battle','first_changed','first_request'):
     matches=[z for z in dat if z['tick']>=60 and (kind=='first_battle' or kind=='first_changed' and z['action']!=z['baseline_action'] or kind=='first_request' and z['request'])]
     if matches:sel.setdefault(matches[0]['tick'],[]).append(kind)
     else:missing.append(kind)
    ar=initial(r)
    for z,(tick,acts) in zip(dat,tp):
     need(tick==ar.tick and action_id(acts[seat],tick<60)==z['action'],'native action mismatch')
     if tick in sel:
      legal=encode(ar,seat)[2];teacher=z['action'];need(legal[teacher],'teacher illegal');expect={k for k,u in enumerate(ACTIONS) if u.get('fire',False) and legal[k]};need(expect==set(z['legal_fire_ids']),'fire-window inequality')
      root=dict(map_index=i,geometry=rec['map'],asymmetric=bool(rec['stratum']['asymmetric']),seat=seat,tick=tick,category=sel[tick],teacher=teacher,teacher_fire=bool(ACTIONS[teacher].get('fire')),legally_available_fire=sorted(expect),native=native(ar),budgets={})
      for budget in p['budgets']:
       seeds=[670000+10000*i+1000*seat+2*tick+j for j in (0,1)]
       with RootPriorContext(lib,seeds,RootPriorConfig(1.1,True,10.83,.25)) as cx,GraphTable(g) as gt,RootPriorSimultaneousSearch(gt,*libs,e,e.fingerprint.encode(),2,root_coverage_profile=EXPERIMENT,policy_target_profile=LCB_PROFILE,cpuct_exploration=1.1,root_prior=cx) as s:
        v=s.run(ar,budget);details=[];tar=snapshot(s,v,diagnostics=details);jj=sorted((list(ab),n) for ab,n in s.root_joint_visits.items());need(sum(n for ab,n in jj)==budget and np.all(v.sum(1)==budget),'joint budget')
        al=tar['target_normalized'][seat];raw=s.root_prior_trace['seats'][seat]['raw_normalized'];prior=s.root.priors[seat];need(all(0<=w<=1 and legal[k] for k,w in enumerate(al) if w>0),'processed support')
        root['budgets'][budget]=dict(seeds=seeds,root_raw_priors=raw,noised_prior=prior.tolist(),both_visits=v.tolist(),joint=jj,processed_int=tar['target_int16'].tolist(),processed_p=tar['target_normalized'].tolist(),teacher_visits=int(v[seat,teacher]),teacher_normalized=float(al[teacher]),legal_fire_raw_mass=float(sum(raw[k] for k in expect)),legal_fire_visit_mass=float(sum(v[seat,k] for k in expect)/budget),legal_fire_processed_mass=float(sum(al[k] for k in expect)))
       need(native(ar)==root['native'],'search changed source root')
      need(root['budgets'][8]['noised_prior']==root['budgets'][32]['noised_prior'],'mismatched exploration noise');records.append(root)
     ar.advance(acts)
    need(ar.terminal and native(ar)==meta['terminal'],'terminal replay')
    facts.append(dict(map_index=i,seat=seat,full_game_ticks=ar.tick,terminal_sha=meta['terminal'],roots=len(sel),missing_categories=missing,source_tape_sha=H(tf),funnel_sha=H(ff)))
    write(out/'partial.json',facts);print(i,seat,len(sel),len(records),flush=True)
 write(out/'roots.json',records);sums={}
 for key,pred in [('all',lambda x:True),('requested',lambda x:x['teacher_fire']),('asymmetric',lambda x:x['asymmetric']),('symmetric',lambda x:not x['asymmetric'])]:
  z=[x for x in records if pred(x)];sums[key]=dict(rows=len(z),by_budget={str(b):dict(target_visited=sum(x['budgets'][b]['teacher_visits']>0 for x in z),target_positive=sum(x['budgets'][b]['teacher_normalized']>0 for x in z),mean_target_prob=sum(x['budgets'][b]['teacher_normalized'] for x in z)/len(z) if z else None,mean_fire_target=sum(x['budgets'][b]['legal_fire_processed_mass'] for x in z)/len(z) if z else None) for b in p['budgets']})
 write(out/'report.json',dict(registration_sha=H(out/'registration.json'),model_fingerprint=e.fingerprint,facts=facts,roots_sha=H(out/'roots.json'),summary=sums,elapsed_sec=time.monotonic()-t0,scope='Conditional root statistics only. No strength, terminal/reward, training, objective or complete KataGo proof.'));print(sums)
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 for k in ('out','course','model'):ap.add_argument('--'+k,required=True)
 main(ap.parse_args())
