"""Verify the public chain and every referenced research evidence version.
Identically named evolving research indexes are not interchangeable.
A stored historical content hash may resolve a past round only; it can never
replace the current queue/authorization checks in duel_resume_evidence.
"""
import argparse,hashlib,json,re
from pathlib import Path,PurePosixPath
from katatank.duel_resume_evidence import verify
def need(v,msg):
 if not v:raise ValueError(msg)
def safe(rel):
 need(isinstance(rel,str) and rel and PurePosixPath(rel).as_posix()==rel and not PurePosixPath(rel).is_absolute() and '..' not in PurePosixPath(rel).parts and '\\' not in rel and not any(ord(c)<32 for c in rel),'invalid evidence path');return rel
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()
def row_refs(r,doc):
 if r=='R48':
  e=doc['evidence'];pairs=[(x['file'],x['sha256']) for x in e.values()]
 elif r=='R49':pairs=list(doc['evidence'].items())
 else:pairs=list(doc['evidence_sha256'].items())
 need(bool(pairs) and len(pairs)==len({r for r,s in pairs}),'empty/duplicate scope')
 for rel,sha in pairs:
  safe(rel);need(isinstance(sha,str) and re.fullmatch('[0-9a-f]{64}',sha),'invalid SHA256')
 return pairs
def resolve(private,rel,sha,cache):
 p=private/safe(rel);arch=private/'history-blobs'/sha
 for k,x in [('current',p),('archived',arch)]:
  need(private in x.resolve().parents and not x.is_symlink(),'escaped/symlinked historical evidence')
  if not x.is_file():continue
  if x not in cache:cache[x]=digest(x)
  if cache[x]==sha:return k
 raise ValueError('historical bytes missing or changed: '+rel+' '+sha)
def check(root,private):
 root=Path(root).resolve();private=Path(private).resolve();v=verify(root);out=[];hashes=set();cache={}
 for r in v['chain']:
  doc=json.loads((root/'katatank/rounds'/(r+'.json')).read_bytes());refs=row_refs(r,doc);arch=[]
  for rel,sha in refs:
   if resolve(private,rel,sha,cache)=='archived':arch.append(dict(path=rel,sha256=sha))
   hashes.add(sha)
  out.append(dict(round=r,refs=len(refs),archived=arch))
 return dict(schema='katatank-all-round-hash-audit-v1',current=v['current'],rounds=out,total_references=sum(x['refs'] for x in out),distinct_sha256=len(hashes),release=v['release'],semantic_correctness_proven=False)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--root',default='.');a.add_argument('--private',required=True);q=a.parse_args();print(json.dumps(check(q.root,q.private),indent=2))
