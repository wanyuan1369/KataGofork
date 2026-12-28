"""Cold, independently isolated standalone execution of all six registered
raw models vs the native reference. Separate from Torch in-process results.
"""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
from katatank.duel_standalone_native import run
from katatank.duel_2p_pool import sha
from katatank.duel_provenance import identity
def main(a):
 out=Path(a.out);m=Path(a.models);exp=Path(a.exports);std=Path(a.standard);old=Path(a.prior);op=Path(a.opponent);maps=Path(a.maps);f=json.loads((exp/'report.json').read_bytes());r=json.loads((std/'registration.json').read_bytes());g=identity()
 assert f['registration_sha']==sha(std/'registration.json') and sha(old)==r['development_roster_sha'] and sha(maps)==json.loads(old.read_bytes())['map_sha'] and not g['dirty'] and set(f['models'])==set(r['models'])
 arms={}
 for k,z in f['models'].items():
  actor=exp/(k+'.py');weight=m/k/'candidate.ckpt';assert z['model_sha']==sha(weight)==r['models'][k]['sha'] and z['sha']==sha(actor)
  arms[k]=dict(source_sha256=sha(actor),profile=g['fire_profile'],checkpoint=sha(weight),export_report_sha=sha(exp/'report.json'),reference_model_log_sha=sha(std/(k+'.jsonl')),platform_limitation='local Linux with declared system BLAS; not official resource parity')
 plan=dict(source=g,arms=arms,keys=r['roster'],schedule=r['schedule'],scope='Do not replace original 96 Torch results. A separate equal 96 cold both-isolated executable tests; no new scope, no sealed sites or reruns.')
 if a.mode=='register':
  out.mkdir(exist_ok=False);(out/'registration.json').write_text(json.dumps(plan,indent=2)+'\n')
  for k,v in arms.items():(out/(k+'-export.json')).write_text(json.dumps(v,indent=2)+'\n')
  return
 assert json.loads((out/'registration.json').read_bytes())==plan
 if a.mode=='lane':
  for k in plan['schedule'][a.index]:
   assert json.loads((out/(k+'-export.json')).read_bytes())==arms[k]
   run(SimpleNamespace(actor=str(exp/(k+'.py')),weight_sha=arms[k]['checkpoint'],maps=str(maps),opponent=str(op),out=str(out/k),export_report=str(out/(k+'-export.json')),prior_reg=str(old)))
  return
 import collections
 facts={}
 for k in arms:
  p=out/k;dat=[json.loads(x) for x in (p/'ordinary.jsonl').read_bytes().splitlines()];rr=json.loads((p/'registration.json').read_bytes());assert rr['actor_sha']==arms[k]['source_sha256'] and len(dat)==16
  counts=collections.Counter(x['outcome'] for x in dat);valid=[]
  for x in dat:
   s=x['seat'];h=x['map_sha256'];assert x['model_sha256']==arms[k]['checkpoint'] and x['tape_file_sha256']==sha(p/'ordinary.jsonl.tapes'/(h+'-'+str(s)+'.json'))
   if x['outcome']!='invalid':assert x['native_fallback_frames']==0 and x['opponent']['native'] and x['opponent']['clock'] and x['tape_complete'] and not x['invalid'] and max(x['peak_ms'])<=100;valid.append(x)
  facts[k]=dict(outcomes=dict(counts),valid=len(valid),tape_dir=k+'/ordinary.jsonl.tapes',eval_sha=sha(p/'ordinary.jsonl'),arm_registration_sha=sha(p/'registration.json'),invalid=[x['invalid'] for x in dat if x['outcome']=='invalid'],max_valid_ms=max((x['peak_ms'][x['seat']] for x in valid),default=None))
 (out/'report.json').write_text(json.dumps(dict(source=g,scope=plan['scope'],registration_sha=sha(out/'registration.json'),models=facts,total=96,promote=False),indent=2)+'\n')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=('register','lane','summarize'));a.add_argument('--index',type=int,choices=(0,1))
 for k in ('out','models','exports','standard','prior','opponent','maps'):a.add_argument('--'+k,required=True)
 main(a.parse_args())
