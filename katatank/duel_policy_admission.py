"""A historical 2P policy label is not legal just because its own old mask allowed it.
Check declared profile AND regenerate current encodings at the exact source
state. Reject rather than prune, renormalize or reinterpret old visit counts.
"""
import argparse,hashlib,json,re
from pathlib import Path
def H(data):return hashlib.sha256(data).hexdigest()
def check_profile(source,active):
 if not isinstance(source,dict) or source.get('dirty') is not False or not re.fullmatch('[0-9a-f]{40}',source.get('commit','')):raise ValueError('unbound source')
 if not active or source.get('fire_profile')!=active:raise ValueError('incompatible policy mask profile: re-search; do not relabel or trim old visits')
def check_visits(stored,current,vs,budget):
 if len(vs)!=37 or len(stored)!=37 or len(current)!=37 or budget<=0 or sum(vs)!=budget or any(x<0 or int(x)!=x for x in vs):raise ValueError('root visit support/budget')
 if any(c and not ok for c,ok in zip(vs,current)):raise ValueError('old positive visits on deployment-illegal action; re-search')
 if list(stored)!=list(current):raise ValueError('root legal set differs even when the removed action had zero visits')
def verify(root,maps,extra=None):
 import numpy as np
 from katatank.duel_safe_fire import profile
 from katatank.duel_2p_train import new_arena
 from katatank.nn_features import encode_public,FEATURE_SCHEMA
 from katatank.search_data import read
 from katatank.baby7_worker import FILE_SHA,ELF_SHA
 root=Path(root);report=json.loads((root/'report.json').read_bytes());active=profile();check_profile(report.get('source'),active)
 budget=report.get('search_budget');records=[];seen=set()
 for row in report['facts']:
  mk=row['map_sha256'];kind=row['source'];p=next((x for x in root.glob('*.npz') if H(x.read_bytes())==row['shard_sha256']),None)
  if p is None or p in seen or mk not in maps:raise ValueError('missing or duplicate shard/setup')
  seen.add(p);ar=new_arena(maps[mk])
  if kind=='selfplay':
   with np.load(p,allow_pickle=False) as z:fp=z['model_fingerprint'].item()
   d=read(p,ar,fp) # original verifier replays public tensors, joint choices and terminal
   if d['playouts']!=budget or len(d['joint_replay'])!=row['decisions']:raise ValueError('selfplay budget/steps')
   records.append(dict(shard=row['shard_sha256'],kind=kind,rows=len(d['legal']),original_joint_and_terminal_replay=True));continue
  seat=row['seat']
  if seat not in (0,1):raise ValueError('two seats only')
  if kind in ('practice_idle','practice_patrol'):
   name=kind.split('_')[-1];candidates=[root/(name+'-'+str(seat)+'.json')];target=row['tape_sha256']
  elif kind=='actual_baby_reanalysis_not_new_match':
   target=row['input_tape_sha256'];candidates=[root/'tapes'/(target+'.json')]
   if extra is not None:candidates += [Path(extra)/(str(i)+'-'+str(seat)+'.json') for i in range(2)]
  else:raise ValueError('unknown policy label source')
  tp=next((x for x in candidates if x.is_file() and H(x.read_bytes())==target),None)
  if tp is None:raise ValueError('missing exact tape for '+row['shard_sha256']+'; supply the known private --tape-store; no provenance override')
  tape=json.loads(tp.read_bytes());events=tape['tape'];f=tape.get('match')
  if kind.startswith('actual_baby') and (not f or f.get('invalid') is not None or f.get('seat')!=seat or f.get('map_sha256')!=mk or f.get('native_fallback_frames')!=0 or f.get('opponent',{}).get('file')!=FILE_SHA or f.get('opponent',{}).get('library')!=ELF_SHA or f['opponent'].get('native') is not True or f['opponent'].get('clock') is not True):raise ValueError('unverified native training tape')
  with np.load(p,allow_pickle=False) as z:
   fields=['spatial','global_input','legal','cell','prep','search_visits','row_terminal_points'];arr=[z[k] for k in fields]
  if any(len(col)!=len(events) for col in arr) or len(events)!=row['decisions']:raise ValueError('unequal trace/sample count')
  for i,(tick,acts) in enumerate(events):
   if ar.tick!=tick or ar.terminal:raise ValueError('decision alignment')
   inputs=encode_public(*ar.observation(seat));check_visits(arr[2][i],inputs[2],arr[5][i],budget)
   if any(not np.array_equal(a[i],b) for a,b in zip(arr,inputs)):raise ValueError('observed feature mismatch under deployment schema')
   if 'root_joint' in tape:
    arm=np.zeros(37,dtype=np.int64)
    for pair,n in tape['root_joint'][i]:
     if len(pair)!=2 or any(not 0<=j<37 for j in pair) or isinstance(n,bool) or not isinstance(n,int) or n<=0:raise ValueError('invalid joint visit')
     arm[pair[seat]]+=n
    if not np.array_equal(arm,arr[5][i]):raise ValueError('replayed marginal disagrees with joint')
   ar.advance(acts)
  raw,changes=ar.native_state_bytes();terminal=H(raw+bytes(changes));points,_=ar.scores()
  if not ar.terminal or not np.all(arr[6]==points[seat]) or points[seat]!=row['points'] or (f and (terminal!=f['terminal_state_sha256'] or list(f['scores'])!=[points[j] for j in (0,1)])):raise ValueError('terminal/utility mismatch')
  records.append(dict(shard=row['shard_sha256'],tape=target,kind=kind,rows=len(events),terminal=terminal,joint_available='root_joint' in tape))
 return dict(schema='katatank-2p-policy-admission-v1',profile=active,feature_schema=FEATURE_SCHEMA,source_report=H((root/'report.json').read_bytes()),rows=sum(i['rows'] for i in records),shards=records,guarantee='Input, legal action support, root budget and historical terminal replayed; original Baby reanalysis lacks persisted full joint counts, not independently proven optimal.')
def main():
 from katatank.duel_2p_train import load_maps
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--maps',required=True);p.add_argument('--tape-store');a=p.parse_args();print(json.dumps(verify(a.run,dict(load_maps(a.maps)),a.tape_store),indent=2))
if __name__=='__main__':main()
