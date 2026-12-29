"""Actual seven-model same reviewed training-row calibration and offline paired projection diagnostic, not a changed learner."""
import collections,json,math,struct,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_r197_generation_receipt import npy
SCHEMA='katatank-r204-actual-value-calibration-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R204ActualValueCalibration' and m['parent_receipt_sha256']==parent,'basis')
 f=verify_files(root,m);h=lambda k:H(f[k].read_bytes());p=read(f['report']);j=read(f['projection']);meta=read(f['metadata']);rows=[json.loads(x)for x in f['coverage_rows'].read_bytes().splitlines()];rowmap={x['row_id']:x for x in rows};n=len(meta)
 need(j['base_sha']==h('report') and p['metadata_sha']==h('metadata') and p['predictions_sha']==h('predictions') and len(rowmap)==len(rows)==len({x['row_id']for x in meta})==n==p['rows']==10024 and set(rowmap)=={x['row_id'] for x in meta} and p['max_archived_producer_prob_abs_error']<1e-6 and p['max_independent_TD_recurrence_error']==0.0,'same all independently reviewed actual rows, archived inference/TD proof')
 names=['P0_raw','P1_raw','P1_swa','P2_raw','P2_swa','P2R_raw','P2R_swa']
 with zipfile.ZipFile(f['predictions']) as z:
  def arr(key,shape):
   size=math.prod(shape);return struct.unpack('<'+'d'*size,npy(z,key,shape,'<f8'))
  y=arr('y',(n,));vv={k:arr(k,(n,3))for k in names+['raw']};qq={k:[v[3*i]+.5*v[3*i+2]for i in range(n)]for k,v in vv.items()};wl={k:[v[3*i]-v[3*i+1]for i in range(n)]for k,v in vv.items()};sr=arr('search',(n,));qq['search']=[(1+x)*.5 for x in sr];td=arr('td',(n,3,3));neg=[sum(td[9*i+3*k]<td[9*i+3*k+1]for i in range(n))for k in range(3)]
 need(set(y)=={0.,1.} and int(sum(y))==p['terminal_win']==3500 and n-int(sum(y))==p['terminal_loss']==6524 and all(y[i]==(rowmap[x['row_id']]['terminal_wl']+1)*.5 for i,x in enumerate(meta)) and neg==[v['wl_negative']for v in p['groups']['all']['td_targets_vs_terminal']]==[2565,892,302],'exact true own terminal sign and original independent TD target sign distribution')
 A={};mean=sum(y)/n;base=mean*(1-mean)
 for name in names:
  tag=name.split('_')[0];b=p['model_bindings'][name];v=vv[name];q=qq[name];w=wl[name];metrics=p['groups']['all']['value'][name]
  need(b['sha']==h(tag.lower()) and all(math.isfinite(x)and 0<=x<=1 for x in v) and all(abs(sum(v[3*i:3*i+3])-1)<1e-6 for i in range(n)),'actual finite softmax and exact checkpoint')
  if tag!='P0':
   k=read(f[tag.lower()+'_learner']);need(b['samples']==k['after']['samples'] and b['swa_n']==k['after']['swa_n'] and b['fp']==k['after']['swa_module' if name.endswith('_swa') else 'raw'],'actual raw vs SWA distinct identity')
  pos=sum(x>0 for x in w);negative=sum(x<0 for x in w);brier=sum((u-v0)**2 for u,v0 in zip(q,y))/n
  need(pos==metrics['wl_positive'] and negative==metrics['wl_negative'] and abs(sum(q)/n-metrics['pred_win_mean'])<1e-8 and abs(brier-metrics['brier'])<1e-8 and abs(sum(v[3*i+2]for i in range(n))/n-metrics['p_nr_mean'])<1e-8 and brier>base,'same-row actual probability calibration, constant baseline superior')
  A[name]=dict(positive=pos,negative=negative,brier=brier,nr=metrics['p_nr_mean'],sign_accuracy=metrics['sign_accuracy'])
 pairs=collections.defaultdict(dict)
 for z,x in enumerate(meta):
  if x['role']=='self':pairs[(x['game'],x['tick'])][x['seat']]=z
 need(len(pairs)==j['pairs']==3353 and all(set(v)=={0,1} and y[v[0]]+y[v[1]]==1 for v in pairs.values()),'actual complementary terminal labels on same-state self roots')
 R={}
 for key,label in [('raw','archived_raw'),('search','archived_search'),('P2R_swa','P2R_swa')]:
  pred=qq[key];err0=err1=rank=0
  for pair in pairs.values():
   i0,i1=pair[0],pair[1];p0,p1=pred[i0],pred[i1];r0=.5*(p0+1-p1);r1=1-r0
   err0+=(p0-y[i0])**2+(p1-y[i1])**2;err1+=(r0-y[i0])**2+(r1-y[i1])**2;rank+=int((p0>p1 and y[i0]==1)or(p1>p0 and y[i1]==1))
  z=j['results']['all_self_pairs'][label];need(abs(err0/(2*len(pairs))-z['before']['brier'])<1e-8 and abs(err1/(2*len(pairs))-z['after']['brier'])<1e-8 and abs(rank/len(pairs)-z['pair_order_accuracy'])<1e-8,'mathematical complement projection algebra and measured original ordering on true terminal outcomes')
  R[label]=dict(before=z['before']['brier'],after=z['after']['brier'],pair_order_accuracy=z['pair_order_accuracy'])
 for tag,count in [('P1',78),('P2',72),('P2R',72)]:
  r=p['actual_updates'][tag];steps=[json.loads(x)for x in f[tag.lower()+'_steps'].read_bytes().splitlines()]
  need(len(steps)==r['steps']==count and r['steps_sha']==h(tag.lower()+'_steps') and len(r['gradients'])==22,'actual original learned value gradients and unchanged step scope')
  active=0
  for key,g in r['gradients'].items():
   vv0=[x['gradient_norms'][key]for x in steps];nz=sum(x is not None and x!=0 for x in vv0)
   need(nz==g['nonzero'] and all(x is None or math.isfinite(x)for x in vv0) and g['finite'],'actual stored gradient counts')
   if nz:need(nz==count and g['raw_l2_delta']>0 and g['swa_l2_delta']>0,'real updated active value head');active+=1
  need(active==10,'10 active value tensors, 12 disabled Go auxiliary tensors')
 return dict(schema='katatank-r204-actual-value-calibration-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(rows=n,actual_win=3500,actual_loss=6524,constant_brier=base,models=A,td_negative_by_horizon=neg,actual_self_pairs=len(pairs),offline_projection=R),scope='Actual held-out-free seven frozen raw/SWA predictions on the same 10024 original training rows only, true target sign and own-seat TD recurrence independently verified, actual value tensors changed every step. Brier recomputed from stored probabilities, all worse than empirical constant baseline; initial/SWA tends almost all positive, final raw tends almost all negative. Same-state offline dual-view complement projection algebraically improves paired Brier but is not a gameplay win or single-agent public input method, no model/training/teacher changes. No evaluation holdout data.',may_promote=False,open=[dict(id='ORIGINAL_LIVE_GENERATION_LEARNING',diagnosis='Actual terminal V/TD signs correct, original optimizer active, but seven same-training-row model predictions all Brier worse than constant, raw flips near all-negative while SWA still near all-positive. Genuine discriminative value learning not established. Complement projection enforces mathematical consistency on paired true zero-sum outcomes, not proven search/game strength. Avoid changing value loss, raw/SWA and guide priors simultaneously.',acceptance='Investigate actual usefully distributed full natural self-owned course with pre-registered same P1 guide/control and strict true clean-active/fire/writer coverage gates; no held geometry. Separate future optional offline dual-seat value-projection or raw-vs-SWA causal experiment (same budget/inputs) only if separately registered and actual original-C natural outcomes, no projection alone counted as strength.')])
