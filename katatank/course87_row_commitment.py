"""Exact original R79 row commitments for the registered R80 2040x8 fit.

A source-file SHA is not proof that a caller supplied that file's actual row.
Bind all consumed numeric tensors and every recorded sample order before the
original trainer executes. This does not authorize future/modified corpora.
"""
import hashlib,json,functools,struct
from types import MappingProxyType
from pathlib import Path
REGISTRY_SHA='bf8b73690e876d471e0e6490a5fa7f3940e97686e4d82746edaf7a82d779ed3d'
# Registry fields intentionally include actual own Q visits and original root
# records, not merely the currently consumed policy/value/TD subset.
FIELDS={
 'tick':('<i8',()),'seat':('<i8',()),'search_visits':('<i4',(37,)),
 'search_q_wl':('<f4',(37,)),'root_wl':('<f8',()),'root_nr':('<f8',()),
 'spatial':('<f4',(40,19,19)),'global_input':('<f4',(143,)),
 'legal':('|b1',(37,)),'cell':('<i8',()),'prep':('|b1',()),
 'target_weights':('<f8',(37,)),'target_utilities':('<f8',(37,)),
 'target_priors':('<f8',(37,)),'target_scales':('<f8',()),
 'target_int16':('<i2',(37,)),'target_normalized':('<f8',(37,)),
 'target_weight_sq':('<f8',(37,)),'target_utility_sq':('<f8',(37,)),
 'chosen':('<i8',()),
}
TD=('<f4',(3,3))
ROW_DOMAIN=b'katatank-r80-observed-canonical-row-v1\0'
def H(b):return hashlib.sha256(b).hexdigest()
def need(v,why):
 if not v:raise ValueError('course87 row commitment: '+why)
def validate_array(v,spec,n):
 import numpy as np
 dt,shape=spec
 need(isinstance(v,np.ndarray) and v.dtype.str==dt and v.shape==(n,)+shape,'wrong shape or dtype')
 return v
from katatank.course80_row_commitment import row_digest
@functools.lru_cache(maxsize=1)
def registry():
 raw=Path(__file__).with_name('course87_row_registry.json').read_bytes()
 need(H(raw)==REGISTRY_SHA,'committed registry mismatch')
 j=json.loads(raw);need(j['schema']=='katatank-r87-egocentric-row-commitment-registry-v1' and len(j['games'])==24 and sum(len(v['rows']) for v in j['games'])==580 and len(j['schedule'])==2040,'registry contract')
 return MappingProxyType({**{k:v for k,v in j.items() if k not in ('games','schedule')},'games':tuple(MappingProxyType({**g,'rows':tuple(g['rows'])}) for g in j['games']),'schedule':tuple((i,tuple(rows)) for i,rows in j['schedule'])})
def selected_rows(data,rows):
 import numpy as np
 r=np.asarray(rows)
 n=len(data['seat'])
 need(r.ndim==1 and r.dtype.kind in 'iu' and len(r)>0 and (r>=0).all() and (r<n).all(),'loss row selectors')
 return [int(i) for i in r]
def validate_bound_rows(data,td,rows=None):
 import numpy as np
 j=registry();label=data.get('course_label_sha');g=next((v for v in j['games'] if v['label']==label),None)
 need(g is not None and data.get('course_converted_sha')==g['converted'] and data.get('course_map_sha')==g['map'] and data.get('hero_seat')==g['seat'],'unregistered labels or converted archive')
 n=len(data['seat']);need(n>0,'empty row batch')
 ids=data.get('course_row_ids');need(isinstance(ids,np.ndarray) and ids.dtype.str=='<i8' and ids.shape==(n,),'original row indices missing')
 need(all(k in data for k in FIELDS),'missing raw observed tensor')
 for k,spec in FIELDS.items():validate_array(data[k],spec,n)
 validate_array(td,TD,n)
 chosen=range(n) if rows is None else selected_rows(data,rows)
 for i in chosen:
  r=int(ids[i]);need(0<=r<len(g['rows']),'unregistered row index')
  need(row_digest(label,r,data,i,td)==g['rows'][r],'tensor/TD payload differs from verified row')
 return True
def course_payload(data):
 return any(k in data for k in ('course_row_ids','course_label_sha','course_map_sha','course_batch_receipt_sha'))
def validate_schedule(data,rows,samples_seen,batch_size):
 j=registry();need(type(samples_seen)==int and 0<=samples_seen<16320 and samples_seen%8==0 and batch_size==8,'registered dose exceeded or wrong batch size')
 step=samples_seen//8;game,expected=j['schedule'][step];label=j['games'][game]['label'];chosen=selected_rows(data,rows)
 actual=data.get('course_row_ids')
 need(data.get('course_label_sha')==label and actual is not None and tuple(int(actual[i]) for i in chosen)==expected,'sample order differs from registered optimizer step')
 return True
