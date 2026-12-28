"""Offline pair on the unchanged known original starts. No site or blind runs.
Publish intent before any evaluation, freeze actual child before evaluating it."""
import argparse,json,subprocess,sys
from pathlib import Path
from katatank.duel_provenance import identity
from katatank.duel_2p_pool import sha
from katatank.duel_generation_comparison import compare
from katatank.baby7_worker import FILE_SHA,ELF_SHA
from katatank.duel_development_roster import require
BASE='d51017619704236a5b78a80ece8188a45e739625f1c0178852c9309317398b6a'
ORIGINAL='707c71e590fac502dae5d45837f9b615f90d01c82f5fe36eb3101cf6b481e1dd'
FORK='0223e92d77f48235e3b3b48e02c5958e4542fbfebf8c8cd8114428e032cbbd91'
read=lambda f:json.loads(f.read_bytes())
def put(p,d):
 with p.open('x') as f:json.dump(d,f,indent=2);f.write('\n')
def main(a):
 w=Path(a.workspace).resolve();out=Path(a.out).resolve();maps=w/'private-fixtures/extra-dev-maps.json';refreg=w/'r68-ordinary-generation/registration.json';training=w/'r70-course-fork';cp={'parent':w/'r64-generation/continued.ckpt','offspring':training/'continued.ckpt'};ident=identity();assert not ident['dirty'] and ident['fire_profile']=='locked-flight-2p-v3'
 assert sha(maps)==ORIGINAL and sha(cp['parent'])==BASE and sha(training/'registration.json')==FORK
 keys=read(refreg)['keys'];require('Baby-native-development',[(g,su,se,seat) for g,seat,se,su in keys]);assert len(keys)==16
 if a.stage=='intent':
  out.mkdir(exist_ok=False);put(out/'intent.json',dict(source=ident,training_plan_sha=FORK,scheduled=['parent','offspring'],keys=keys,ordinary_map_sha=ORIGINAL,prospective_parent=BASE,offspring_source='actual D510 continuation from the two registered R70 original-style joint MCTS forks; never choose from candidates by ordinary results',opponent=[FILE_SHA,ELF_SHA],study='Known standard development 8 maps both seats, free preparation, pre-registered model identity selection and keys. If one model or run fails, record invalid or not started; no substitution. No response deadline warmup or platform parity assumption.'));return
 intent=read(out/'intent.json');assert intent['source']==ident and intent['keys']==keys and intent['training_plan_sha']==FORK
 if a.stage=='freeze':
  run=read(training/'report.json');assert run['registration_sha']==FORK and len(run['steps'])==12 and sha(cp['offspring'])!=BASE and run['source']==read(training/'registration.json')['source']
  put(out/'registration.json',dict(purpose='Previously committed actual parent and original-style P/V/TD child on the unchanged normal Baby roster; no alternative model or retest substitutions.',source=ident,feature='katatank-public-subcell-v2',training_report_sha=sha(training/'report.json'),opponent=[FILE_SHA,ELF_SHA],map_sha=ORIGINAL,keys=keys,weights={k:sha(v) for k,v in cp.items()},previously_seen_roster=True,intent_sha=sha(out/'intent.json'),rule='Both native and clock verified, zero fallback for each valid game, <=100 ms, no warmup, terminal tape and original referee; keep timeouts in denominator.'));return
 if a.stage=='conclude':put(out/'conclusion.json',compare(out));return
 arm=a.stage;assert arm in cp
 if arm=='offspring':assert read(out/'registration.json')['weights'][arm]==sha(cp[arm])
 else:assert intent['prospective_parent']==sha(cp[arm])
 rival=Path(a.opponent).resolve();assert sha(rival)==FILE_SHA
 v=out/(arm+'.jsonl');subprocess.run([sys.executable,'-m','katatank.duel_2p_pool','--maps',str(maps),'--opponent',str(rival),'--checkpoint',str(cp[arm]),'--out',str(v),'--count','8','--start','0','--threads','1'],check=True)
 p=out/(arm+'-verdict.json');r=subprocess.run([sys.executable,'-m','katatank.duel_safety_gate','--maps',str(maps),'--log',str(v),'--out',str(p),'--require-guard']);assert r.returncode in (0,1) and p.is_file();(out/(arm+'-verdict.exit')).write_text(str(r.returncode)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('intent','freeze','parent','offspring','conclude'));p.add_argument('--workspace',required=True);p.add_argument('--out',required=True);p.add_argument('--opponent');main(p.parse_args())
