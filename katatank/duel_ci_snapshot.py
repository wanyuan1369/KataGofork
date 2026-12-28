"""Read-only GitHub / verified TLS, exact workflow+repo+branch+candidate SHA.
No token, dispatch, admin, email or site action. Both pointers and the raw
material used to derive the private gate are separately retained.
"""
import argparse,datetime,hashlib,json,re,urllib.request
from pathlib import Path
from katatank.duel_feedback import atomic
REPO='wanyuan1369/KataGofork';API='https://api.github.com/repos/'+REPO
WORKFLOW='.github/workflows/katatank-2p-evidence.yml'
BRANCH='katatank-2p-baby7-20261228'
STEPS={'compare':'Pinned reproduction then live upstream / fork / candidate','separate-controller/independent':'Verify candidate with pinned controller object','separate-controller/semantic-probes':'Require corrected candidate to reject all eight counterexamples','separate-controller/optimizer-probes':'Independent optimizer reference'}
def fetch(path):
 req=urllib.request.Request(API+path,headers={'Accept':'application/vnd.github+json','User-Agent':'katatank-read-only-ci-evidence'})
 with urllib.request.urlopen(req,timeout=25) as resp:
    if resp.geturl()!=API+path:raise ValueError('unexpected redirect')
    return json.load(resp)
def normalize(run,items,cm,sha):
 if not re.fullmatch('[0-9a-f]{40}',sha) or cm['sha']!=sha or run['head_sha']!=sha or run['head_branch']!=BRANCH or run['event']!='push' or run['path']!=WORKFLOW or run['head_repository']['full_name']!=REPO:raise ValueError('run not bound to expected repo/branch/sha/workflow')
 if items['total_count']!=len(items['jobs']):raise ValueError('truncated job list')
 jobs={};passed={};steps={}
 for j in items['jobs']:
    name='/'.join(v.strip() for v in j['name'].split('/'))
    if name in jobs or j['run_id']!=run['id'] or j['head_sha']!=sha:raise ValueError('unbound or duplicated job')
    jobs[name]=j.get('conclusion') or j['status'];steps[name]=[{k:s[k] for k in ('name','conclusion')} for s in j.get('steps',[])]
    passed[name]=jobs[name]=='success' and any(s['name']==STEPS.get(name) and s['conclusion']=='success' for s in steps[name])
 return dict(schema='katatank-github-ci-v1',run=run['id'],commit=sha,tree=cm['commit']['tree']['sha'],html_url=run['html_url'],actor=run['triggering_actor']['login'],conclusion=run['conclusion'] or run['status'],enclosing_status=run['status'],executed_jobs=sum(bool(steps[n]) for n in jobs),reported_jobs=len(jobs),jobs=jobs,steps=steps,live_three_way_pass=passed.get('compare',False),independent_semantics_executed=all(passed.get(k,False) for k in STEPS if k!='compare'),external_organizational_attestation=False)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--commit',required=True);ap.add_argument('--run',type=int,required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 if not re.fullmatch('[0-9a-f]{40}',a.commit) or a.run<=0:raise ValueError('invalid identity')
 o=Path(a.out)
 if o.exists():raise ValueError('immutable snapshot name already used')
 run=fetch('/actions/runs/'+str(a.run));jobs=fetch('/actions/runs/'+str(a.run)+'/jobs?per_page=100');cm=fetch('/commits/'+a.commit)
 doc=normalize(run,jobs,cm,a.commit);doc['checked_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
 # Keep hashes of API payloads. Do not re-publish full response containing emails.
 doc['payload_sha256']={k:hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest() for k,v in [('run',run),('jobs',jobs),('commit',cm)]};atomic(o,doc)
 print(json.dumps({k:doc[k] for k in ['run','commit','conclusion','executed_jobs','live_three_way_pass','independent_semantics_executed']}))
if __name__=='__main__':main()
