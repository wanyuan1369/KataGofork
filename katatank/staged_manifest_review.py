"""Explicit staged-object registration. Does not approve algorithms or CI.
No auto-description, auto-accept, force, git add, git commit, fetch or push.
"""
import argparse,hashlib,json,os,re,subprocess,tempfile
from pathlib import Path,PurePosixPath
BASE='7c2d949c89872bcb040e8ee1189cd3193ee4a3bb'
FROZEN_AGENTS='bc12539a6daf09ccd02793200db63c1791337d7d'
FILE='katatank/manifest.json'; OID=re.compile(r'[a-f0-9]{40}\Z')
H=lambda b:hashlib.sha256(b).hexdigest()
def need(v,msg):
 if not v:raise ValueError(msg)
def git(repo,*a):return subprocess.check_output(['git','-C',str(repo),*a])
def tree(repo,ref):
 return {p.decode():dict(mode=m.decode(),type=t.decode(),oid=h.decode()) for x in git(repo,'ls-tree','-rz',ref).split(b'\0') if x for keys,p in [x.split(b'\t',1)] for m,t,h in [keys.split()]}
def indexed(repo):
 a={}
 for row in git(repo,'ls-files','--stage','-z').split(b'\0'):
  if not row:continue
  h,p=row.split(b'\t',1);mode,oid,stage=h.decode().split();need(stage=='0','unmerged stage');a[p.decode()]=dict(mode=mode,type='blob',oid=oid)
 return a
def safe(p):
 q=PurePosixPath(p);return isinstance(p,str) and q.as_posix()==p and (p.startswith('katatank/') or re.fullmatch(r'\.github/workflows/katatank[-\w]*\.ya?ml',p)) and '..' not in q.parts and not q.is_absolute() and not any(ord(x)<32 or x=='\\' for x in p)
def prepare(original,tip,stage,old,path=FILE):
 for p,o in original.items():need(tip.get(p)==o and stage.get(p)==o,'changed original source: '+p)
 prior=set(tip)-set(original)
 need(prior==set(old) and path in old,'previous candidate must have a complete registered-object manifest')
 for p in prior-{path}:need(old[p]['status']=='A' and old[p].get('object')==tip[p],'previous candidate already drifted: '+p)
 need(stage.get(path)==tip.get(path),'do not stage a hand-edited manifest')
 need(not (set(tip)-set(stage)),'deletion requires separate human-approved migration, not this tool')
 delta={}
 for p,o in stage.items():
  if tip.get(p)==o:continue
  # Explicit root-approved restoration to the old independent frozen object only.
  # Do not permit arbitrary new or modified root-level instructions.
  restore_frozen_agents=(p=='AGENTS.md' and p in prior and p in old and o==dict(mode='100644',type='blob',oid=FROZEN_AGENTS))
  need((safe(p) or restore_frozen_agents) and p!=path and o['mode']=='100644' and o['type']=='blob' and bool(OID.fullmatch(o['oid'])),'unsupported staged path/object: '+p)
  need(p not in ('katatank/audit.py','katatank/KATAGO.lock.json') and not p.endswith('/audit.py'),'locked audit definitions cannot be updated through this tool')
  delta[p]=o
 return delta
def fill(old,delta,review,head):
 need(review.get('schema')=='katatank-explicit-staged-review-v1' and review.get('original')==BASE and review.get('parent')==head and bool(OID.fullmatch(head)),'wrong review basis')
 items=review['entries'];need(isinstance(items,dict) and set(items)==set(delta),'missing or extra review entry')
 obj={k:dict(v) for k,v in old.items()}
 for p,o in delta.items():
  r=items[p];need(set(r)=={'object','reason','reference'} and r['object']==o,'unreviewed exact staged object: '+p)
  for k in ('reason','reference'):
   need(isinstance(r[k],str) and len(r[k].strip())>=12 and r[k].strip().lower() not in ('to be reviewed','not applicable','automatically approved') and not any(ord(c)<32 for c in r[k]),'explicit '+k+' required: '+p)
  # Store the new review, preserving all prior explanations once rather than
  # silently replacing why the original adaptation had been approved.
  rec=dict(status='A',reason=r['reason'].strip(),reference=r['reference'].strip(),object=dict(o))
  if p in old:
   hist=list(old[p].get('previous_reviews',[]));hist.append({k:old[p][k] for k in ('reason','reference','object')});rec['previous_reviews']=hist
  obj[p]=rec
 return obj
def main(repo,review,sha,write):
 root=Path(repo).resolve();f=root/FILE;head=git(root,'rev-parse','HEAD').decode().strip()
 need(git(root,'merge-base',head,BASE).decode().strip()==BASE,'wrong pristine baseline')
 oldbytes=git(root,'show',head+':'+FILE);need(f.read_bytes()==oldbytes,'refuse dirty manifest')
 old=json.loads(oldbytes);stage=indexed(root);delta=prepare(tree(root,BASE),tree(root,head),stage,old)
 if review is None:
  need(not write and sha is None,'writing requires a reviewed manifest');return dict(schema='katatank-explicit-staged-review-v1',original=BASE,parent=head,entries={p:dict(object=o,reason='',reference='') for p,o in sorted(delta.items())})
 raw=Path(review).read_bytes();need(sha and H(raw)==sha,'supply the exact SHA-256 of consciously reviewed entries');res=fill(old,delta,json.loads(raw),head);b=(json.dumps(res,indent=2,ensure_ascii=False,sort_keys=True)+'\n').encode()
 if write:
  # No writes if HEAD, index or manifest changed since validating.
  need(git(root,'rev-parse','HEAD').decode().strip()==head and indexed(root)==stage and f.read_bytes()==oldbytes,'checkout changed during review')
  j,p=tempfile.mkstemp(dir=f.parent)
  try:
   with os.fdopen(j,'wb') as fd:fd.write(b);fd.flush();os.fsync(fd.fileno())
   os.chmod(p,0o644);os.replace(p,f)
  finally:
   if os.path.exists(p):os.unlink(p)
 return dict(dry_run=not write,reviewed_files=len(delta),sha256=H(b),behavior_audit=False,message='Re-run the pinned and live comparators on the real final commit; do not infer behavioral approval.')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--repo',default='.');a.add_argument('--review');a.add_argument('--review-sha256');a.add_argument('--write',action='store_true');x=a.parse_args();print(json.dumps(main(x.repo,x.review,x.review_sha256,x.write),indent=2))
