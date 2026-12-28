"""Fixed complete two-source conditional own game corpus, not simultaneous selfplay."""
import hashlib,json,math,collections
from pathlib import Path
import numpy as np
from katatank.course80_row_commitment import FIELDS,TD,row_digest
SCHEMA='katatank-r92-two-source-conditional-course16-pvt-v1'
SOURCE='r79_r90_verified_own_conditional_marginal_search'
PINS={'r80-capacity/corpus.json':'e91d7810f8679669d77e10875915238fe85d05e887b0ac02ad9ede6721ae9823','r79-course/verified-final-index.json':'9183173bf3e99b3ee95b0070501d55075c35c700c09982f8b1254dda2556058c','r90-root-course/registration.json':'76395bc3abc6a5fe5ee55493b7f08ead0ced205e8cccfa7db233248cb2b0850f','r90-root-course/prefix-8-report.json':'e572e60e3e013cdca8f34c3ebc73de2b5b000ab7ade45e74794910d0f268ba8a','r90-root-course/prefix-8-independent.json':'d5be882d361aab1b17434427ebc71a6c9f5b9d9935162dbf87b435bbe99237fe','r90-root-course/final-summary.json':'d37ec965a854984004befafb4feb2c4f9357758ebcbc24ae86ba44f2522c206b','r80-capacity/b4c32/initial.ckpt':'0693c23f5748e171d157e21402e092b2456a6af4c08b9f67e8c7da936b88bbc3','r80-capacity/b4c32/candidate.ckpt':'804a853f4520e1c668af62c20d0a262ff141b8325af0d5b064a51d1dcb530623'}
SEED=711228;SAMPLE_SEED=9222847;STEPS=2040;BS=8;ROWS=857
def H(b):return hashlib.sha256(b).hexdigest()
def sha(p):return H(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def need(v,m):
 if not v:raise ValueError(m)
def check(w):
 for p,h in PINS.items():need(sha(w/p)==h,'source exact '+p)
 r80=read(w/'r80-capacity/corpus.json');idx=read(w/'r79-course/verified-final-index.json');r90=read(w/'r90-root-course/registration.json');ind=read(w/'r90-root-course/prefix-8-independent.json');rep=read(w/'r90-root-course/prefix-8-report.json')
 need(idx['counts']['rows']==idx['counts']['td_rows']==971 and len(idx['facts'])==48 and ind['counts']['rows']==ind['counts']['td_rows']==531 and ind['counts']['rerun_initial_searches']==32 and len(ind['facts'])==32 and len(rep['rows'])==32,'complete independent receipts')
 need(r90['source']['commit']=='b1b5941b0ccb2e2c799db0b1ce30f6184af6f0db' and r90['source']['tree']=='11d074b284a77dd460c272ccf6392b7e7860fd26' and not r90['source']['dirty'] and r90['baby_role']=='not_present' and ind['source']==r90['source'] and ind['report_sha']==PINS['r90-root-course/prefix-8-report.json'],'actual R90 receipt')
 need(rep['registration_sha']==PINS['r90-root-course/registration.json'],'R90 exact reg')
 entries=[]
 for e in r80['guide_entries']:
  f=next(x for x in idx['facts'] if x['map']==e['map'] and x['seat']==e['seat'] and x['mode']=='guide')
  need(f['labels_sha']==e['labels_sha'] and f['trace_sha']==e['trace_sha'] and f['td_rows']==e['rows'] and f['points']==e['points'] and f['terminal'],'R79 original receipt')
  entries.append(dict(**e,archive='r79-course',receipt=PINS['r79-course/verified-final-index.json'],root_sha=None,root_tick=60,baby_role='not_present'))
 for g in r90['roots']:
  f=next(x for x in ind['facts'] if x['map']==g['map'] and x['seat']==g['seat'] and x['mode']=='guide')
  t=next(x for x in rep['rows'] if x['map']==g['map'] and x['seat']==g['seat'] and x['mode']=='guide')
  p=w/'r90-root-course'/f"full-{g['index']}-{g['seat']}-guide";need(f['root_sha']==g['root_sha'] and f['root_tick']==g['root_tick'] and f['terminal'] and t['terminal'] and f['td_rows']==t['td_rows'] and f['points']==t['points'] and f['trace_sha']==t['trace_sha'] and f['labels_sha']==t['labels_sha'],'R90 independent receipt')
  entries.append(dict(index=g['index'],map=g['map'],seat=g['seat'],mode='guide',report_sha=sha(p/'report.json'),labels_sha=f['labels_sha'],trace_sha=f['trace_sha'],rows=f['td_rows'],points=f['points'],pure_active_win=f['pure_active_win'],effective_hits=f['effective_own_hits'],batch_receipt=PINS['r90-root-course/prefix-8-independent.json'],archive='r90-root-course',receipt=PINS['r90-root-course/prefix-8-independent.json'],root_sha=g['root_sha'],root_tick=g['root_tick'],baby_role='not_present'))
 need(len(entries)==40 and sum(x['rows'] for x in entries[:24])==580 and sum(x['rows'] for x in entries[24:])==277 and len({x['labels_sha'] for x in entries})==40,'fixed full course')
 need(len({x['map'] for x in entries})==20,'20 training map geometries')
 chunks=[];games=[]
 for e in entries:
  p=w/e['archive']/f"full-{e['index']}-{e['seat']}-guide";need(sha(p/'actual-search.npz')==e['labels_sha'] and sha(p/'trace.json.gz')==e['trace_sha'] and sha(p/'report.json')==e['report_sha'],'actual archive')
  with np.load(p/'actual-search.npz',allow_pickle=False) as z:x={k:z[k].copy() for k in FIELDS};td=z['td'].copy();points=z['terminal_points'].copy()
  n=e['rows'];need(n>0 and all(x[k].dtype.str==dt and x[k].shape==(n,)+shape for k,(dt,shape) in FIELDS.items()) and td.dtype.str==TD[0] and td.shape==(n,)+TD[1] and np.array_equal(points,e['points']) and np.all(x['seat']==e['seat']) and np.all(x['search_visits'].sum(1)==16) and int(x['tick'][0])==e['root_tick'],'exact raw source fields')
  games.append(dict(label=e['labels_sha'],map=e['map'],seat=e['seat'],points=e['points'],receipt=e['receipt'],batch_receipt=e['batch_receipt'],archive=e['archive'],root_sha=e['root_sha'],root_tick=e['root_tick'],rows=[row_digest(e['labels_sha'],i,x,i,td) for i in range(n)]))
  chunks.append((x,td,points))
 rng=np.random.default_rng(SAMPLE_SEED);seq=rng.permutation(np.tile(np.arange(40),51));queues=[]
 for g in games:
  n=len(g['rows']);ids=np.concatenate([rng.permutation(n) for _ in range(math.ceil(408/n))])[:408];need(len(set(ids))==n,'all row coverage');queues.append(iter(ids.tolist()))
 order=[[int(j),[next(queues[int(j)]) for _ in range(8)]] for j in seq];need(len(order)==2040 and set((j,i) for j,ids in order for i in ids)=={(j,i) for j,g in enumerate(games) for i in range(len(g['rows']))},'coverage/dose')
 registry=dict(schema='katatank-r92-two-source-row-registry-v1',source_schema=SCHEMA,source=SOURCE,pins=PINS,games=games,schedule=order,baby_role='not_present',model_source='original KataGo V15 B4 fresh seed711228; exact same initial tensors and optimizer as R80, original C referee',dose=dict(steps=2040,batch=8,seed=SEED,sample_seed=SAMPLE_SEED,per_game_batches=51))
 return registry,entries,chunks
if __name__=='__main__':
 import sys
 w=Path(sys.argv[1]);p=Path(sys.argv[2]);r,e,_=check(w);p.write_text(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False));print('REGISTRY',sha(p),len(e),sum(x['rows'] for x in e))
