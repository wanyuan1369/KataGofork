"""The exact bound assumes strict ordinary real-number order, not engineered rounding ties.
Exact integer ordering check and original floating-point readout on the
registered training corpus only. No independently generated game implied."""
import ast,collections,io,json,math,re,struct,zipfile
from pathlib import Path
from katatank.duel_course_review import H,inside,need,read
from katatank.duel_finite_ranking import finite
from katatank.duel_bridge_receipt import i64_vector
SCHEMA='katatank-191-rank-constraint-v1'
def numeric(pack,key,shape,dtype,fmt):
 blob=zipfile.ZipFile(pack);q=blob.getinfo(key+'.npy');need(0<q.file_size<2_000_000,'vector too big');f=io.BytesIO(blob.read(q));blob.close()
 need(f.read(8)==b'\x93NUMPY\x01\x00','npy magic');n=struct.unpack('<H',f.read(2))[0];need(n<4096,'header');x=ast.literal_eval(f.read(n).decode().strip());need(x==dict(descr=dtype,fortran_order=False,shape=shape),'npy type');flat=struct.unpack('<'+str(math.prod(shape))+fmt,f.read())
 return flat if len(shape)==1 else [flat[i:i+shape[1]] for i in range(0,len(flat),shape[1])]
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch('[A-Za-z0-9-]{1,50}',m['id']),'basis');files={}
 for n,v in m['artifacts'].items():
  f=inside(root,v['file']);need(H(f.read_bytes())==v['sha256'],'changed '+n);files[n]=f
 report=read(files['observed']);proof=read(files['proof']);frozen=read(files['frozen']);registry=read(files['reg']);y=i64_vector(files['data'],5);need(len(y)==191 and report['model_data']==registry['course_sha']==H(files['data'].read_bytes()),'labels or set')
 out={}
 for name in ('baseline','uniform','stratified'):
  fp=files[name];d=report['actors'][name];ck=registry['base_sha'] if name=='baseline' else frozen[name]['sha'];p=proof['actors'][name]
  need(d['checkpoint_sha']==ck and d['weighted_source_sha']==H(fp.read_bytes())==p['source_sha'] and list(numeric(fp,'targets',(191,),'<i8','q'))==y,'actor or target')
  xx=numeric(fp,'features',(191,8),'<f4','f');gg=numeric(fp,'legal',(191,37),'|b1','?');ww=numeric(fp,'weights',(37,8),'<f4','f');ll=numeric(fp,'actual_logits',(191,37),'<f4','f')
  cols=[i for i in range(8) if any(x[i]!=0 for x in xx)];need(len(cols)==1 and all(x[cols[0]]>0 for x in xx),'not a single positive ray');c=cols[0];gmap={};choices=[]
  for x,mask,l,target in zip(xx,gg,ll,y):
   need(mask[target],'illegal target');ids=[i for i,leg in enumerate(mask) if leg];choice=max(ids,key=lambda j:l[j]);choices.append(choice)
   for j in ids:need(struct.unpack('<f',struct.pack('<f',x[c]*ww[j][c]))[0]==l[j],'original logit changed')
   key=sum(int(v)<<(39-j) for j,v in enumerate(mask)).to_bytes(5,'big').hex();gmap.setdefault(key,collections.Counter())[target]+=1
  groups=[dict(mask=mask,targets={str(k):v for k,v in hist.items()}) for mask,hist in gmap.items()];z=finite(groups,37);need(z['exact_correct']==p['corpus_bound']['exact_correct'] and z['settings_examined']==p['corpus_bound']['settings_examined'],'exact finite limit');weights=p['corpus_bound']['integer_witness']
  n=sum(max((i for i,b in enumerate(mask) if b),key=weights.__getitem__)==t for mask,t in zip(gg,y));need(n==z['exact_correct'] and tuple(choices)==numeric(fp,'chosen',(191,),'<i8','q'),'witness/logit disagreement')
  out[name]=dict(active_column=c,positive_rows=191,zero_other_columns=7,masks=len(groups),actual_correct=sum(a==b for a,b in zip(choices,y)),exact_fixed_last_layer_max=n,settings=z['settings_examined'])
 return dict(schema='katatank-frozen-feature-proof-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(actors=out),scope='Exact bound only for these unchanged original no-bias output features, legal masks and deterministic argmax on 191 own training rows. No full-model impossibility, no new games.',may_promote=False,open=[dict(id='STATE_CONDITIONED_POLICY_FEATURES',diagnosis='Original, fully covered and fire-stratified networks have exactly seven zero channels at all 191 own-action cells. The final linear layer sees a positive multiple of the same vector, so it cannot independently rank actions at different states with the same mask.',acceptance='Improve features earlier than the frozen output layer through preregistered noncollapsed original-architecture controls or mixed true search signals; measure recovered feature rank, legal margins, holdout behavior and responsive opponent games. The 66/191 witness is a diagnostic, not a deployment candidate.')])
