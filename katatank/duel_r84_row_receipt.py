"""Independently recompute canonical commitments directly from actual stored
NPY bytes without depending on NumPy or the candidate row hash implementation."""
import ast,hashlib,io,json,math,struct,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.course80_row_commitment import FIELDS,TD,ROW_DOMAIN,REGISTRY_SHA
SCHEMA='katatank-r84-actual-row-provenance-v1'
def payload(z,k,n,dt,shape):
 info=z.getinfo(k+'.npy');need(0<info.file_size<16_000_000,'bounded NPY data')
 b=io.BytesIO(z.read(info));need(b.read(8)==b'\x93NUMPY\x01\x00','expected NPY version')
 hlen=struct.unpack('<H',b.read(2))[0];need(hlen<4096,'header too long')
 need(ast.literal_eval(b.read(hlen).decode().strip())==dict(descr=dt,fortran_order=False,shape=(n,)+shape),'exact archived tensor schema')
 item=int(dt[-1]);raw=b.read();width=item*math.prod(shape);need(len(raw)==n*width,'truncated original tensor');return raw,width
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R84RowCommitment' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r=read(f['registry']);c=read(f['corpus']);o=read(f['order']);q=read(f['report']);old=read(f['old_fit'])
 need(h('registry')==REGISTRY_SHA==q['registry_sha'] and h('corpus')==r['corpus_sha']==q['source_corpus_sha'] and h('order')==r['order_sha']==q['source_order_sha'] and r['schedule']==o and r['source_index_sha']==h('source_index') and q['source']['dirty'] is False,'source binding')
 need(len(r['games'])==len(c['guide_entries'])==24 and len(o)==2040,'all registered games')
 rows=0
 for g,e in zip(r['games'],c['guide_entries']):
  p=f['source_index'].parent/f"full-{e['index']}-{e['seat']}-guide"/'actual-search.npz';label=H(p.read_bytes());n=e['rows'];need(label==g['label']==e['labels_sha'] and e['map']==g['map'] and e['seat']==g['seat'] and len(g['rows'])==n,'wrong complete registered game')
  with zipfile.ZipFile(p) as z:arr={k:payload(z,k,n,dt,shape) for k,(dt,shape) in list(FIELDS.items())+[('td',TD)]}
  for i in range(n):
   a=hashlib.sha256(ROW_DOMAIN);a.update(bytes.fromhex(label));a.update(struct.pack('<I',i))
   for k,(dt,shape) in list(FIELDS.items())+[('td',TD)]:
    b,width=arr[k];a.update(k.encode()+b'\0'+dt.encode()+b'\0'+bytes([len(shape)]));a.update(b''.join(struct.pack('<I',s) for s in shape));a.update(b[i*width:(i+1)*width])
   need(a.hexdigest()==g['rows'][i],'exact original row byte commitment');rows+=1
 need(rows==q['full_replayed_rows']==580 and q['source_games']==24 and q['schedule_steps']==len(o)==2040 and q['validated_exposures']==16320,'actual proof counts')
 names={'spatial-retained-digests','global-retained-digests','TD-valid-distribution-retained-digests','Q-retained-digests','false-row-index-retained-file-sha','missing-original-row','recomputed-genuine-target-and-feature-row-retained-id','source-relabeling-retained-course-metadata','valid-genuine-row-different-schedule','resumed-optimizer-source-switch'}
 need(set(q['negative_controls'])==names and all(x.startswith(('course80 row commitment','course80 source relabeling','course80 optimizer source lock')) for x in q['negative_controls'].values()),'missing negative')
 for i,(a,b) in enumerate(zip(q['actual_positive_first_steps'],old['steps']),1):need(a['step']==i and a['metrics']==b['metrics'] and a['gradient_fields']==len(b['gradients']) and a['gradient_exact'] is True,'positive original training mismatch')
 need(len(q['actual_positive_first_steps'])==6 and q['after']==q['resumed'] and q['after']['samples']==48 and q['checkpoint_sha']==h('ckpt'),'bound checkpoint')
 return dict(schema='katatank-r84-exact-row-commitment-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(origin=dict(baby_role='not_present',baby_action_labels=False,opponent='own responsive rival',parameters='original V15 matched R80 source and registered sample order'),registered_rows=rows,registered_games=24,steps=2040,exposures=16320,negative_controls=q['negative_controls'],positive_exact_steps=6,registry_sha=REGISTRY_SHA,candidate_source=q['source'],resumed_checkpoint_sha=h('ckpt')),scope='Verified registered R80 source and original exact sample plan, canonical row payload and TD, actual six original step parity and persisted source lock. No new strength, no general defense against arbitrary code modification or new unregistered source.',may_promote=False,open=[dict(id='CANONICAL_SOURCE_ROW_BOUNDARY',diagnosis='Previous course16 gate trusted declared file hashes after rows were sliced. Exact per-source row commitment and per-step registered schedule now close this demonstrated swap/feature/TD loophole for this fixed corpus, and source lock survives checkpoint load. Full generic source and future representation registries not yet reviewed.',acceptance='Every new corpus/representation/future schedule must create a distinct actual verified immutable registry before training. Test self-consistent forged labels, valid different rows and arbitrary source swaps; keep all input/target/TD bytes and original row identity bound into the actual loss/optimizer, preserve historical scopes. Obtain independent controller branch acceptance and true external strength only after verified new student.')])
