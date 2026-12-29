"""Actual frozen value correction on old physical child pairs, not a strength claim."""
import collections,math,struct
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files,array_bytes
from katatank.duel_ray_receipt import numeric
SCHEMA='katatank-r175-actual-frozen-value-direction-and-policy-collapse-v1'
def stats(q):return dict(negative=sum(x<0 for x in q),positive=sum(x>0 for x in q),zero=sum(x==0 for x in q),min=min(q),max=max(q))
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R175ActualValueDirectionAndPolicyCollapse' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 z=read(f['report']);i=read(f['independent']);old=read(f['r155_report']);p=f['r155_data'];need(not z['source']['dirty'] and z['source']==i['source'] and i['original_report_sha']==h('report') and z['r155_data']==i['r155_data_sha']==h('r155_data') and z['r155_report']==h('r155_report') and z['r158_diag_source']==h('r158_source') and len(z['branches'])==81 and z['physical_roots']==8 and len(z['pairs'])==i['physical_pairs']==25,'actual fixed prior physical child data and independent real original network forward')
 arms=('parent','hero-v','peer-v');r0=numeric(p,'root',(81,),'<i8','q');a0=numeric(p,'action',(81,),'<i8','q');B={(b['root'],b['action']):b for b in z['branches']};N={k:j for j,k in enumerate(zip(r0,a0))};need(set(B)==set(N) and len(B)==81,'all old physical children, no selection')
 data={}
 for key,shape,dt in [('spatial',(81,2,40,19,19),'<f4'),('global_input',(81,2,143),'<f4'),('legal',(81,2,97),'|b1'),('cell',(81,2),'<i8'),('prep',(81,2),'|b1'),('value_logits',(81,2,3),'<f4'),('value_probs',(81,2,3),'<f4')]:
  b=array_bytes(p,key,shape,dt);sz=len(b)//162;data[key]=[b[j:j+sz] for j in range(0,len(b),sz)]
 for arm in arms:
  f0=z['models'][arm];need(f0[1]==h('model_'+arm),'actual frozen weight from original trained arm')
  for k,b in B.items():
   x=b['values'][arm];need(len(x['logits'])==len(x['probs'])==len(x['wl'])==len(x['backed'])==2,'both seats actual value outputs')
   for s in (0,1):
    L=x['logits'][s];P=x['probs'][s];t=[math.exp(v-max(L)) for v in L];t=[v/sum(t) for v in t]
    need(len(L)==len(P)==3 and all(math.isfinite(v) for v in L+P) and max(abs(a-b0) for a,b0 in zip(P,t))<1e-6 and math.isclose(x['wl'][s],P[0]-P[1],abs_tol=1e-6) and (b['terminal'] or math.isclose(x['wl'][s],x['backed'][s],abs_tol=1e-6)),'actual logits, independently mathematically derived value; terminal override separated')
    if arm=='parent':
     idx=2*N[k]+s;need(all(math.isclose(a,b0,abs_tol=1e-6) for a,b0 in zip(L,struct.unpack('<3f',data['value_logits'][idx]))) and all(math.isclose(a,b0,abs_tol=1e-6) for a,b0 in zip(P,struct.unpack('<3f',data['value_probs'][idx]))),'same actual parent value arrays from prior audit')
 pairs={(x['root'],p0['fire_id'],p0['no_fire_id']):p0 for x in old['roots'] for p0 in x['pairs']};need(set(pairs)=={(x['root'],x['fire'],x['no_fire']) for x in z['pairs']},'all25 exact old same-motion physical pairs')
 D=collections.defaultdict(lambda:collections.defaultdict(lambda:[[],[]]));term=0
 for x in z['pairs']:
  k=x['root'];a=(k,x['fire']);b=(k,x['no_fire']);ba=B[a];bb=B[b];p0=pairs[k,x['fire'],x['no_fire']]
  need(x['own_hp_delta']==p0['own_hp_delta']==0 and x['enemy_hp_delta']==p0['enemy_hp_delta']==-1 and ba['hp']==p0['fire']['hp'] and bb['hp']==p0['no_fire']['hp'] and ba['terminal']==p0['fire']['terminal'] and bb['terminal']==p0['no_fire']['terminal'],'actual physical hit, no own HP change')
  term+=ba['terminal'] and bb['terminal']
  for s in (0,1):
   idx=2*N[a]+s;idy=2*N[b]+s
   A=struct.unpack('<143f',data['global_input'][idx]);V=struct.unpack('<143f',data['global_input'][idy]);dif=[j for j,(u,v) in enumerate(zip(A,V)) if u!=v];need(dif==[42 if s==0 else 21] and math.isclose(abs(A[dif[0]]-V[dif[0]]),.1,abs_tol=1e-6) and x['input_diff'][s]==dict(cell=0,global_input=1,legal=0,prep=0,spatial=0) and all(data[n][idx]==data[n][idy] for n in ('spatial','legal','cell','prep')),'actual both-public observation sole physical HP difference')
   for arm in arms:
    u=ba['values'][arm];v=bb['values'][arm];d=x['values'][arm]
    for name,key in [('raw_delta','wl'),('backed_delta','backed')]:
     w=u[key][s]-v[key][s];need(math.isclose(w,d[name][s],abs_tol=1e-12),'exact actual old value contrast');D[arm][name][s].append(w)
 need(term==i['terminal_pairs']==4 and sum(v['terminal'] for v in B.values())==15,'four old paired outcomes already terminal, 15 actual terminal children among all81')
 F={}
 for arm in arms:
  x={k:[stats(y) for y in v] for k,v in D[arm].items()};q=z['summaries'][arm];ind=i['arms'][arm];need(x==q and ind['raw_delta']==D[arm]['raw_delta'][0] and ind['raw_positive']==x['raw_delta'][0]['positive'] and ind['raw_negative']==x['raw_delta'][0]['negative'],'all true logits and independent exact pair deltas')
  F[arm]=x
 need([F[a]['raw_delta'][0]['positive'] for a in arms]==[0,25,25] and [F[a]['raw_delta'][1]['negative'] for a in arms]==[10,5,25] and [F[a]['backed_delta'][0]['positive'] for a in arms]==[0,21,21] and all(F[a]['backed_delta'][0]['zero']==4 for a in arms),'real local value repair, not universal theorem or strength')
 hist=collections.Counter();target=collections.Counter();batt=0;fire=0;V=collections.Counter();actual=collections.Counter();actions=read(f['actions'])['action_dict']
 for key,x in z['corpus'].items():
  sid,dirname=key.split('/');d=f['reg'+sid].parent/dirname;L=d/'learner.npz';R=read(d/'receipt.json');n=x['rows'];need(x['learner_sha']==H(L.read_bytes()) and x['receipt_sha']==H((d/'receipt.json').read_bytes()) and x['td_sha']==H((d/'td.npy').read_bytes()) and n==R['roots'] and x['terminal']==R['end']['points'][R['plan']['hero'] if sid=='160' else R['hero']],'actual corpus row/terminal source')
  t=numeric(L,'tick',(n,),'<i4','i');c=numeric(L,'chosen',(n,),'<i2','h');e=numeric(L,'executed_action',(n,),'<i2','h');y=numeric(L,'target_int16',(n,97),'<i2','h')
  hist.update(str(v) for v in c);actual.update(str(v) for v in e);target.update(str(max(range(97),key=q0.__getitem__)) for q0 in y);batt+=sum(v>=60 for v in t);V[str(x['terminal'])]+=n;fire+=sum(any(v>0 and actions[str(a)].get('fire',False) for a,v in enumerate(q0)) for q0 in y)
 need(len(z['corpus'])==22 and sum(hist.values())==i['roots']==1369 and batt==i['battle']==1129 and V==z['terminal_rows']==i['terminal_rows']=={'0.0':1335,'100.0':34} and hist==z['chosen'] and actual==z['executed'] and target==z['target_argmax'] and fire==34,'all original data, terminal value imbalance without made-up labels')
 for arm in arms:
  x=z['predictions'][arm];y=i['arms'][arm];need(x['battle']==y['battle'] and x['fire_argmax']==y['fire_argmax'] and x['target_argmax_match']==y['target_argmax_match'] and x['wl_by_terminal']==y['terminal_v'] and x['fire_target_rows']==fire and sum(x['battle'].values())==batt,'independently real model all-original-root predictions and collapse histograms')
 need(z['predictions']['parent']['battle']['15']==1077 and z['predictions']['hero-v']['battle']['81']==1109 and z['predictions']['peer-v']['battle']=={'61':1129},'actual severe behavior collapse, no new strength claim')
 return dict(schema='katatank-r175-actual-frozen-value-direction-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(actual_physical_children=81,pairs=25,already_terminal_pairs=4,value_contrasts=F,actual_roots=1369,battle_roots=1129,true_terminal_hist=dict(V),policy_fire_target_rows=fire,actual_predictions=z['predictions']),scope='All previous R155 true original-C physical children and same-motion pairs, independently recomputed actual frozen original V15 logits from three model bytes, exact original float32 softmax. Both public views sole HP feature change. Real own WL direction corrected in both R167 learners on all25 old pairs; 4 already terminal pairs remain zero true backed difference. Peer has both-seat correct directional contrast, hero mostly same sign at opposing view. Actual fixed training corpus all1369 roots, 1335 losing/34 winning, strong policy action collapse; results descriptive on old states only, no new game or competitive improvement, no HP reward.',may_promote=False,open=[dict(id='STATE_CONDITIONED_POLICY_FEATURES',diagnosis='True both-perspective terminal V training corrects local R155 actual same-motion hit value direction (parent25 negative, both students25 positive), peer opponent direction also25 negative. Nevertheless old1129 battle roots peer chooses exact same action61 across all, zero fire; true policy target only34 rows with fire support, terminal1335 loss34 win. This explains why value-only direction correction did not yield real ordinary strength.',acceptance='Do not equate local value direction or lower loss with strength. Measure actual terminal-return search with real diverse winning and losing full paths, original visited P support and original PUCT/LCB; increase genuine action/terminal diversity and avoid maximizing raw imitation of a single route; evaluate only frozen complete new ordinary results under real deadlines.')])
