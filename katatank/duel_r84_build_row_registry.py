"""Rebuild the exact committed registry from the verified private NPZ files
and R80 preregistered sample schedule. No raw observations are published."""
import argparse,json
from pathlib import Path
import numpy as np
from katatank.course80_row_commitment import FIELDS,TD,row_digest,H,need,validate_array
from katatank.policy_target_schema import COURSE80_INDEX_SHA,COURSE80_LABELS
def build(workspace):
 w=Path(workspace);p=w/'r79-course';fit=w/'r80-capacity';idx=p/'verified-final-index.json';reg=p/'registration.json';c=fit/'corpus.json';o=fit/'sample-order.json'
 need(H(idx.read_bytes())==COURSE80_INDEX_SHA,'independent index')
 manifest=json.loads(c.read_bytes());data=json.loads(idx.read_bytes());order=json.loads(o.read_bytes());need(manifest['index_sha']==COURSE80_INDEX_SHA and H(o.read_bytes())==manifest['order_sha'] and H(reg.read_bytes())==manifest['registration_sha'] and len(order)==2040,'registration')
 exact={(x['map'],x['seat']):x for x in data['facts'] if x['mode']=='guide'};entries=manifest['guide_entries'];need(len(exact)==len(entries)==24,'guide complete')
 games=[];seen=set()
 for e in entries:
  k=(e['map'],e['seat']);need(k not in seen and k in exact,'foreign/duplicate sample');seen.add(k);a=exact[k];path=p/f"full-{e['index']}-{e['seat']}-guide"/'actual-search.npz';label=H(path.read_bytes());n=e['rows']
  need(label==e['labels_sha']==a['labels_sha'] and n==a['td_rows'] and COURSE80_LABELS[label]==(e['map'],e['seat'],tuple(e['points']),e['batch_receipt']),'source identity')
  with np.load(path,allow_pickle=False) as z:x={k:z[k].copy() for k in z.files}
  for k,s in FIELDS.items():validate_array(x[k],s,n)
  validate_array(x['td'],TD,n)
  games.append(dict(label=label,map=e['map'],seat=e['seat'],rows=[row_digest(label,i,x,i,x['td']) for i in range(n)]))
 need(sum(len(g['rows']) for g in games)==580,'incomplete rows')
 for j,ids in order:need(0<=j<len(games) and len(ids)==8 and all(type(i)==int and 0<=i<len(games[j]['rows']) for i in ids),'wrong schedule')
 return dict(schema='katatank-r80-row-commitment-registry-v1',corpus_sha=H(c.read_bytes()),source_index_sha=COURSE80_INDEX_SHA,order_sha=H(o.read_bytes()),games=games,schedule=order)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--workspace',required=True,type=Path);a.add_argument('--out',required=True,type=Path);v=a.parse_args();b=(json.dumps(build(v.workspace),ensure_ascii=True,sort_keys=True,separators=(',',':'))+'\n').encode();v.out.write_bytes(b);print(H(b))
