"""R87 frozen row-level experiment admission. No optimizer or model update.
The standalone audit authorizes neither runtime training nor arbitrary schema aliases.
"""
import argparse, collections, hashlib, json, pathlib
import numpy as np
SCHEMA='katatank-r87-verified-egocentric-course16-pvt-v1'
SOURCE='r79_verified_label_preserving_ego_reencoding'
SOURCE_COMMIT='fbe7eba92db9765325ed276c78d1dd805a935a2d'
TREE='546bedcf3b76049ce4e7e7e3b23523c7317af371'
INPUT='katatank-public-egocentric19-v1'
ORIGINAL='katatank-public-subcell-v2'
PINS={
'r85-ego/registration.json':'6be714a9e8c6899a4f4c51357e536cb94dbe6c6bf24f1914d11dbd8aa59d22a6',
'r85-ego/report.json':'9293ad792c0020b013328fa9e65a92979b5f0b15a4d7efbe20a1eb33a7d0c153',
'r85-ego/rows.json':'c78e845ed04aa7156deda1ab71c352b7aaa1a3970befc108cc016e1487f14b3d',
'r85-ego/independent-file-verify.json':'3e431d9801a41f41402e72dd1f50b35d93cbf4f88447f534b0b4a0c205a3665b',
'r80-capacity/corpus.json':'e91d7810f8679669d77e10875915238fe85d05e887b0ac02ad9ede6721ae9823',
'r80-capacity/sample-order.json':'80eea1dd4c73a4cf7bd0f2fbbb78840ea1137c325f6e4f5fe874111de38a68b4',
'r79-course/verified-final-index.json':'9183173bf3e99b3ee95b0070501d55075c35c700c09982f8b1254dda2556058c',
'r80-capacity/b4c32/initial.ckpt':'0693c23f5748e171d157e21402e092b2456a6af4c08b9f67e8c7da936b88bbc3',
'r80-capacity/b4c32/candidate.ckpt':'804a853f4520e1c668af62c20d0a262ff141b8325af0d5b064a51d1dcb530623'}
def need(ok,msg):
 if not ok: raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def array_digest(d,keys):
 h=hashlib.sha256()
 for k in sorted(keys):
  a=np.asarray(d[k]); h.update(k.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
 return h.hexdigest()
def load(w):
 for k,v in PINS.items():need(sha(w/k)==v,'pin mismatch '+k)
 plan=read(w/'r85-ego/registration.json');rep=read(w/'r85-ego/report.json');ind=read(w/'r85-ego/independent-file-verify.json');rows=read(w/'r85-ego/rows.json');old=read(w/'r80-capacity/corpus.json');order=read(w/'r80-capacity/sample-order.json')
 need(all(q['source']['commit']==SOURCE_COMMIT and q['source']['tree']==TREE and not q['source']['dirty'] for q in (plan,rep,ind)),'conversion identity')
 need(plan['new_schema']==INPUT and plan['old_schema']==ORIGINAL and plan['target_source']==SOURCE,'schema identity')
 need(len(plan['entries'])==len(rep['facts'])==len(ind['records'])==len(old['guide_entries'])==24,'complete 24')
 actual=[];rr=[]
 for j,(e,f,i,o) in enumerate(zip(plan['entries'],rep['facts'],ind['records'],old['guide_entries'])):
  need(all(e[k]==f[k]==o[k] for k in ('index','map','seat','rows','labels_sha','trace_sha','report_sha','points')),'game identity')
  need(all(i[k]==f[k] for k in ('map','seat','rows','converted_sha','nonspatial_digest','terminal_sha')),'independent record')
  p=w/'r79-course'/f"full-{e['index']}-{e['seat']}-guide";q=w/'r85-ego'/f['file']
  need(sha(p/'actual-search.npz')==e['labels_sha'] and sha(p/'trace.json.gz')==e['trace_sha'] and sha(p/'report.json')==e['report_sha'] and sha(q)==f['converted_sha'],'source file SHA')
  with np.load(p/'actual-search.npz',allow_pickle=False) as z,np.load(q,allow_pickle=False) as y:
   a={k:z[k].copy() for k in z.files};b={k:y[k].copy() for k in y.files}
  need(b['schema'].item()==plan['target_schema'] and b['source'].item()==SOURCE and b['input_feature_schema'].item()==INPUT and b['origin_labels_sha'].item()==e['labels_sha'] and b['origin_trace_sha'].item()==e['trace_sha'] and b['conversion_registration_sha'].item()==PINS['r85-ego/registration.json'],'converted archive typed metadata')
  common=set(a)-{'spatial','cell'}; need(all(a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and a[k].tobytes()==b[k].tobytes() for k in common),'unchanged full field bytes')
  need(len(a['tick'])==e['rows']>0 and np.all(b['cell']==180) and a['spatial'].shape==b['spatial'].shape==(e['rows'],40,19,19) and np.all(b['search_visits'].sum(1)==16),'positive rows/shape/center/visits')
  varying=[k for k in common if a[k].ndim and a[k].shape[0]==e['rows'] and k!='terminal_points']
  for t in range(e['rows']):
   oldrow={k:a[k][t] if k in varying or k in ('spatial','cell') else a[k] for k in a};newrow={k:b[k][t] if k in varying or k in ('spatial','cell') else b[k] for k in a}
   h=array_digest(oldrow,common);need(h==array_digest(newrow,common),'nonspatial row')
   rr.append(dict(game=j,row=t,tick=int(a['tick'][t]),original_label_sha=e['labels_sha'],converted_label_sha=f['converted_sha'],old_spatial_cell_sha=array_digest(oldrow,{'spatial','cell'}),new_spatial_cell_sha=array_digest(newrow,{'spatial','cell'}),nonspatial_sha=h))
  actual.append(dict(**o,converted_sha=f['converted_sha'],source_schema=plan['target_schema'],source_tag=SOURCE,file=f['file'],old_field_names=sorted(a),nonspatial_sha=array_digest(a,common),spatial_sha=array_digest(b,{'spatial','cell'})))
 need(len(rr)==len(rows)==580 and len(order)==2040,'complete row count')
 counts=collections.Counter((j,k) for j,inds in order for k in inds);need(len(counts)==580 and sum(counts.values())==16320 and set(counts)=={(j,k) for j,e in enumerate(actual) for k in range(e['rows'])} and all(len(inds)==8 for j,inds in order),'identical full schedule')
 need(collections.Counter(j for j,inds in order)=={j:85 for j in range(24)},'85 batches/game')
 return dict(schema=SCHEMA,source=SOURCE,source_commit=SOURCE_COMMIT,source_tree=TREE,input_schema=INPUT,original_input_schema=ORIGINAL,pins=PINS,entries=actual,rows=rr,registered_dose=dict(steps=2040,batch=8,samples=16320,seed=711228,config='b4c32',optimizer='SGD',lr_scale=1.,swa_period=96,no_lr_warmup=False),counts=dict(games=24,rows=580,training_updates=0,independent_new_games=0),scope='single spatial/cell adaptation; legacy PVT/TD/raw source unchanged; no training admission until separate common strict runtime approval; no old checkpoint cross-schema load; known R80 dev only first, new heldout gated')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args()
 a.output.write_text(json.dumps(load(a.workspace),indent=2,sort_keys=True,allow_nan=False))
 print('R87_STATIC_ADMISSION',sha(a.output))
