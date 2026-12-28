"""Periodic independent fetch-and-compare without changing any user branch.

A local clean tree, stale SHA, or cached workflow is never a fresh result. All
objects live in a temporary bare repository; the comparator itself is locked
to the historical independently reviewed object. No writes to remote repos.
"""
import argparse,datetime,hashlib,json,re,subprocess,sys,tempfile
from pathlib import Path
OFFICIAL='https://github.com/lightvector/KataGo.git'
FORK='https://github.com/wanyuan1369/KataGofork.git'
BASE='7c2d949c89872bcb040e8ee1189cd3193ee4a3bb'
COMPARATOR_COMMIT='c25a35f81f6c2991c5018f7f5f8e523bb6e50bda'
COMPARATOR_BLOB='8762175df906cf6cb751df5ff25f08b1949196d4'
PORT='katatank-2p-baby7-20261228'
HEX=re.compile(r'[0-9a-f]{40}\Z')
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def need(v,msg):
 if not v:raise ValueError(msg)
def refs(rows):
 d={}
 for l in rows.splitlines():
  a,b=l.split('\t');need(HEX.fullmatch(a) and b.startswith('refs/heads/') and b not in d,'unexpected/duplicate ref');d[b]=a
 return d
def gh(repo,*args):
 r=subprocess.run(['git','-C',str(repo),'-c','credential.helper=','-c','core.askPass=',*args],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120,check=False)
 if r.returncode!=0:raise ValueError('public Git step failed: '+args[0]+' ('+str(r.returncode)+')')
 return r.stdout
def head_snapshot(repo):
 a=refs(gh(repo,'ls-remote','--exit-code',OFFICIAL,'refs/heads/master').decode());b=refs(gh(repo,'ls-remote','--exit-code',FORK,'refs/heads/master','refs/heads/'+PORT).decode())
 return dict(official=a['refs/heads/master'],fork=b['refs/heads/master'],candidate=b['refs/heads/'+PORT])
def digest(b):return hashlib.sha256(b).hexdigest()
def workflow_view(c,ci):
 # Separate scope: run conclusions can describe the exact candidate SHA but
 # never prove anything about the newly fetched upstream without its artifact.
 if ci is None:return dict(state='UNVERIFIED',candidate=c)
 if ci.get('sha')!=c:return dict(state='STALE',candidate=c,recorded_candidate=ci.get('sha'))
 rows=ci.get('jobs',[]);required={'compare','evidence-contract','separate-controller / independent','separate-controller / semantic-probes','separate-controller / optimizer-probes','required-verdict'}
 d={}
 for a in rows:
  need(a['name'] not in d,'duplicate job name');d[a['name']]=[a['status'],a['conclusion']]
 ok=all(d.get(a)==['completed','success'] for a in required)
 return dict(state='REPORTED_PASS' if ok else 'REPORTED_BLOCKED',candidate=c,run_id=ci['run_id'],jobs=d,scope='Reported candidate-only CI; independent authorizations and a separately verified live artifact are required, not supplied by this label.')
def verify_report(r,expected):
 need(all(r[k]==expected[k] for k in ('official','fork')) and r['port']==expected['candidate'] and r['base']==BASE,'comparator bound to other revisions')
def collect(ci=None):
 o=dict(schema='katatank-fresh-three-way-readonly-v1',started_utc=utc(),refs=None,release='BLOCKED',current_workflow=None,stable_double_read=False,comparisons={},ended_utc=None)
 try:
  with tempfile.TemporaryDirectory(prefix='katatank-readonly-drift-') as tmp:
   p=Path(tmp);bare=p/'isolated.git';subprocess.run(['git','init','--bare','-q',str(bare)],timeout=30,check=True)
   b=head_snapshot(bare);o['refs']=b
   for k,url,ref in [('official',OFFICIAL,'refs/heads/master'),('fork',FORK,'refs/heads/master'),('candidate',FORK,'refs/heads/'+PORT)]:
    sub='refs/readonly/'+k
    gh(bare,'fetch','--quiet','--no-tags','--no-recurse-submodules',url,ref+':'+sub)
    need(gh(bare,'rev-parse',sub).decode().strip()==b[k],'head changed during download: '+k)
   need(head_snapshot(bare)==b,'head changed during snapshot');o['stable_double_read']=True
   oid=gh(bare,'rev-parse',COMPARATOR_COMMIT+':katatank/audit.py').decode().strip()
   need(oid==COMPARATOR_BLOB,'locked comparator missing or changed')
   (bare/'katatank').mkdir();cmp=bare/'katatank/readonly_locked.py';raw=gh(bare,'show',COMPARATOR_COMMIT+':katatank/audit.py');cmp.write_bytes(raw);o['comparator']=dict(commit=COMPARATOR_COMMIT,blob=oid,sha256=digest(raw))
   for k,a,d in [('pinned',BASE,BASE),('live',b['official'],b['fork'])]:
    r=subprocess.run([sys.executable,str(cmp),a,d,b['candidate']],capture_output=True,timeout=120)
    need(r.returncode in (0,1),'locked comparator execution error')
    j=json.loads(r.stdout);verify_report(j,dict(official=a,fork=d,candidate=b['candidate']))
    o['comparisons'][k]=dict(exit=r.returncode,stdout_sha256=digest(r.stdout),report=j)
   o['current_workflow']=workflow_view(b['candidate'],ci)
   o['comparator_state']='CLEAR_FOR_THIS_FETCH' if all(x['exit']==0 for x in o['comparisons'].values()) else 'DRIFT_OR_MANIFEST_FAILURE'
 except (ValueError,KeyError,OSError,subprocess.SubprocessError) as e:
  o['error_type']=type(e).__name__;o['error']=str(e).split('\n')[0][:250];o['comparator_state']='UNVERIFIED'
 o['ended_utc']=utc()
 return o
def main():
 p=argparse.ArgumentParser();p.add_argument('--ci-record',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 c=json.loads(a.ci_record.read_bytes()) if a.ci_record else None
 o=collect(c)
 with a.out.open('x') as f:json.dump(o,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in o.items() if k!='comparisons'}))
 return int(o['comparator_state']!='CLEAR_FOR_THIS_FETCH')
if __name__=='__main__':raise SystemExit(main())
