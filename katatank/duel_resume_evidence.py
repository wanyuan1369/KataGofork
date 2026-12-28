"""Verify public round-chain and active resume pointers; optionally verify private bytes.
Does not infer skill from a hash, rerun matches, or edit old receipts.
"""
import argparse,hashlib,json,re
from pathlib import Path
def H(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(p.read_bytes())
def verify(root,private=None):
 root=Path(root).resolve();d=root/'katatank';ptr=load(d/'rounds/LATEST.json');active=load(d/'PROGRESS.json')['duel_2p'];protocol=active['next_round_protocol']
 cid=ptr['round'];visited=[];link=ptr;latest=None
 while True:
  ident=link['round']
  if not re.fullmatch('R[1-9][0-9]*',ident) or ident in visited:raise ValueError('broken round chain')
  path='katatank/rounds/'+ident+'.json'
  if link.get('path',path)!=path:raise ValueError('unexpected round path')
  b=(root/path).read_bytes()
  if H(b)!=link['sha256']:raise ValueError('round bytes differ: '+ident)
  doc=json.loads(b)
  if doc.get('round',ident)!=ident or doc.get('release')!=link.get('release',doc.get('release')):raise ValueError('round scope/release mismatch')
  if latest is None:latest=doc
  visited.append(ident);link=doc.get('previous') or doc.get('previous_public')
  if link is None:
   if ident!='R48':raise ValueError('missing previous round before protocol origin')
   break
  if not re.fullmatch('R[1-9][0-9]*',link.get('round','')) or int(link['round'][1:])>=int(ident[1:]):raise ValueError('invalid previous round ordering')
 if active.get('latest_evidence_ledger')!=ptr['path'] or protocol.get('immutable_round')!=ptr['path'] or protocol.get('last_actual_private_round')!=ptr['private_verified_queue_seed'] or protocol.get('revision')!=ptr['private_queue_revision'] or protocol.get('receipt_sha256')!=ptr['private_receipt_sha256']:raise ValueError('stale PROGRESS resume pointer')
 if ptr.get('open_task_ids')!=[x['id'] for x in latest['next']]:raise ValueError('public open-task list differs')
 checked=0
 if private is not None:
  private=Path(private).resolve();q=load(private/'round-queue/queue.json');rid=ptr['private_verified_queue_seed'];rr=(private/'round-queue'/('receipt-'+rid+'.json')).read_bytes()
  if q['last_round']!=rid or q['revision']!=ptr['private_queue_revision'] or H(rr)!=ptr['private_receipt_sha256'] or json.loads(rr)['round_id']!=rid:raise ValueError('private receipt does not match this published checkpoint; preserve it and make a new checkpoint if it is newer')
  for name,sha in latest['evidence_sha256'].items():
   p=(private/name).resolve()
   if private not in p.parents or not p.is_file() or H(p.read_bytes())!=sha:raise ValueError('missing/incorrect private artifact: '+name)
   checked+=1
 return dict(current=cid,chain=visited,checked_private_artifacts=checked,private_verified=private is not None,release=ptr['release'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--private');a=p.parse_args();print(json.dumps(verify(a.root,a.private)))
