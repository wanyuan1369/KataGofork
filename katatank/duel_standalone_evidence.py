"""Do not replace nominal failures with a retest, even when loader setup is fixed."""
from pathlib import Path
import json,hashlib,collections
from katatank.duel_development_roster import require,SCOPE
from katatank.duel_generation_native_review import rosterkey,issues
from katatank.duel_course_review import read,need,H
def summarize(before,after,cold,archive):
 out={}
 for name,d in [('first_environment',Path(before)),('blas_declared',Path(after))]:
  reg=read(d/'registration.json');raw=d/'ordinary.jsonl';rows=[json.loads(s) for s in raw.read_bytes().splitlines()];ver=read(d/'safety.json');need(reg['actor_sha']==cold['agent_sha']==archive['agent_sha'] and H(raw.read_bytes())==ver['source_eval_sha256'],'wrong standalone code or safety output')
  roster=require(SCOPE,[rosterkey(z) for z in rows]);need(all(z['source']==reg['code'] and z['model_sha256']==reg['weight_sha'] and z['standalone_sha256']==reg['actor_sha'] for z in rows),'mismatched code/weights');tt=collections.Counter();bad=[];prep=[];battle=[];start=[]
  for z in rows:
   seat=z['seat'];tp=d/'ordinary.jsonl.tapes'/(z['map_sha256']+'-'+str(seat)+'.json');need(H(tp.read_bytes())==z['tape_file_sha256'],'tape mismatch');tt[z['outcome']]+=1
   if 'own_ready_ms' in z:start.append(z['own_ready_ms'])
   for t,v in z['first_action_latencies']:
    (prep if t==0 else battle).append(v)
   if z['invalid']:
    need(z['outcome']=='invalid' and not z['tape_complete'],'false completedness');bad.append(dict(hero_seat=seat,**z['invalid']));continue
   need(z['tape_complete'] and z['native_fallback_frames']==0 and z['opponent']['clock'] is True and z['opponent']['native'] is True and set([z['opponent']['file'],z['opponent']['library']])==set(reg['opponent']),'opponent identity or fallback');h=hashlib.sha256();actions=read(tp)
   for tick,a in actions:h.update(json.dumps(a,sort_keys=True,separators=(',',':')).encode()+b'\n')
   need(h.hexdigest()==z['trace_sha256'] and z['calls']==[len(actions)]*2 and max(z['peak_ms'])<=100,'invalid decisions or deadline')
   need(z['scores'][seat]=={'win':100,'draw':50,'loss':0}[z['outcome']],'inconsistent result')
  need(dict(tt-collections.Counter(invalid=tt['invalid']))==ver['WDL'] and ver['games']==len(rows)==16 and ver['valid']==16-len(bad),'incorrect denominator')
  out[name]=dict(wdl_invalid=dict(tt),valid=ver['valid'],invalid=bad,registered=roster,guard={k:ver[k] for k in ('own_shots','hits_on_opponent','self_hits','selfshot_deaths','eligible_decisions','safety_gate')},first_request_max_ms=max(prep) if prep else None,first_battle_count=len(battle),first_battle_max_ms=max(battle) if battle else None,import_plus_start_max_ms=max(start) if start else None,peak_valid_ms=max((max(z['peak_ms']) for z in rows if not z['invalid']),default=None))
 need(cold['fresh_processes']==len(cold['trials']) and cold['over_100']==sum(r['ipc_wall_ms']>100 for trial in cold['trials'] for r in trial['results']) and not cold['cpu_quota_0_5_applied'] and not cold['official_sandbox'],'cold or resource report mismatch')
 return dict(scope='Offline local Linux x86_64 with embedded own compiled game rule witness; no website authorization, equivalence, submission or 0.5 CPU proof.',implementation_weight=reg['weight_sha'],actor_sha=cold['agent_sha'],initial_loader_error='libblas.so.3 unreachable in namespace; import fails before playing, not a loss',separate_schedules=out,cold_processes=cold['fresh_processes'],cold_total_requests=cold['calls'],cold_over100=cold['over_100'],trace_decisions=archive['counts']['decisions'],export_max_probability_error=archive['max_probability_diff'],promote=False)
if __name__=='__main__':
 import sys
 print(json.dumps(summarize(sys.argv[1],sys.argv[2],read(Path(sys.argv[3])),read(Path(sys.argv[4]))),indent=2))
