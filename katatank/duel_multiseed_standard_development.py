"""No promotion, private blind roster or website. Known original 8-map
development roster, full 2P native black-box. All 6 preselected trained actors,
including failed controls. Invalids retained, never silently retried.
"""
import argparse,collections,hashlib,json,os,subprocess,sys
from pathlib import Path
from katatank.duel_provenance import identity,setup_id
from katatank.duel_2p_train import load_maps
from katatank.duel_2p_pool import sha,FILE_SHA,ELF_SHA
def need(x,s):
 if not x:raise ValueError(s)
def put(p,z):p.write_text(json.dumps(z,indent=2)+'\n')
def read(p):return json.loads(p.read_bytes())
def main(a):
 src=identity();pool=Path(a.maps).resolve();out=Path(a.out).resolve();models=Path(a.models).resolve();prior=Path(a.roster).resolve();opp=Path(a.opponent).resolve();r=read(models/'report.json');maps=load_maps(pool);old=read(prior);need(not src['dirty'] and sha(opp)==FILE_SHA and len(maps)==8 and sha(pool)==old['map_sha'],'pinned opponent and original development roster')
 keys=[(g,seat,row['seed'],setup_id(row)) for g,row in maps for seat in (0,1)];need(json.loads(json.dumps(keys))==old['keys'],'same spawn keys');frozen={}
 for m in r['models']:
  k=m['mode']+'-'+str(m['seed']);ck=models/k/'candidate.ckpt';need(sha(ck)==m['checkpoint_sha'] and m['full_resume_verified'] and k not in frozen,'actual model');frozen[k]=dict(file=ck.name,sha=sha(ck),formula=m['mode'],seed=m['seed'],raw=m['raw_fingerprint'],swa_not_evaluated=m['swa_fingerprint'])
 roster={(s+'-'+str(i)) for i in (617,122803,671228) for s in ('old','mixed')};need(set(frozen)==roster,'missing comparison arms')
 order=[['old-617','mixed-122803','old-671228'],['mixed-617','old-122803','mixed-671228']];plan=dict(source=src,models=frozen,development_roster_sha=sha(prior),roster=keys,schedule=order,model_report_sha=sha(models/'report.json'),model_gate_failed=not r['all_model_integrity_gate'],new_sealed_holdout_opened=r['holdout_opened'],opponent=dict(file=FILE_SHA,library=ELF_SHA,native=True,clock=True,budget_ms=15.),policy='public observations, free preparation, greedy raw NN+public locked-flight legality, no heuristic; only isolated opponent has its original native clock; compare same setup both seats; prior heldout gate remains closed, deliberately test all constant actors by way of known-development diagnosis. Logs for invalid or deadline remain. No new blind maps and no tuning based on these outcomes.')
 reg=out/'registration.json'
 if a.mode=='register':
  out.mkdir(exist_ok=False);put(reg,plan);return
 need(read(reg)==json.loads(json.dumps(plan)),'registration changed')
 if a.mode=='lane':
  for k in order[a.index]:
   name=out/(k+'.jsonl');need(not name.exists() and not (out/(k+'-verdict.json')).exists(),'refuse overwrite or retry');args=['--maps',str(pool),'--opponent',str(opp),'--checkpoint',str(models/k/'candidate.ckpt'),'--out',str(name),'--start','0','--count','8','--threads','1'];s=subprocess.run([sys.executable,'-m','katatank.duel_2p_pool',*args],check=False)
   need(s.returncode==0,'raw evaluation process failed '+k)
   q=subprocess.run([sys.executable,'-m','katatank.duel_safety_gate','--maps',str(pool),'--log',str(name),'--out',str(out/(k+'-verdict.json')),'--require-guard'],check=False);need(q.returncode in (0,1) and (out/(k+'-verdict.json')).is_file(),'no real verdict');(out/(k+'-verdict.exit')).write_text(str(q.returncode)+'\n');print(k,'completed',flush=True)
  return
 facts={}
 for k,m in frozen.items():
  nf=out/(k+'.jsonl');lines=[json.loads(z) for z in nf.read_bytes().splitlines()];v=read(out/(k+'-verdict.json'));need([(z['map_sha256'],z['seat'],z['seed'],z['setup_sha256']) for z in lines]==keys and v['source_eval_sha256']==sha(nf) and len(v['details'])==16,'incomplete original roster')
  need(all(z['source']==src and z['model_sha256']==m['sha'] and z['profile_ablation'] is False for z in lines),'wrong actor')
  for z in lines:
   if z['outcome']!='invalid':
    need(z['opponent']==plan['opponent'] and z.get('invalid') is None and sha(Path(str(nf)+'.tapes')/(z['map_sha256']+'-'+str(z['seat'])+'.json'))==z['tape_file_sha256'],'fallback or wrong tape')
  outcome=dict(collections.Counter(z['outcome'] for z in lines));errs=[z['invalid'] for z in lines if z['outcome']=='invalid']
  facts[k]=dict(outcomes=outcome,invalid=errs,shots=v['own_shots'],hits=v['hits_on_opponent'],self_hits=v['self_hits'],selfshot_deaths=v['selfshot_deaths'],valid=v['valid'],source_log_sha=sha(nf),verdict_sha=sha(out/(k+'-verdict.json')),canonical_sha=m['sha'])
 put(out/'conclusion.json',dict(registration_sha=sha(reg),models=facts,total=96,promote=False,scope='known original-spawn dev maps only, no blind games'));print({k:v['outcomes'] for k,v in facts.items()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('register','lane','summarize'));p.add_argument('--index',type=int,choices=(0,1));
 for k in ('out','models','roster','maps','opponent'):p.add_argument('--'+k,required=True)
 main(p.parse_args())
