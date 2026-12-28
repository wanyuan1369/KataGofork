"""Raw evidence accounting: conditional search contrast and observed state
representation. None of these bounded offline probes is a strict timed win."""
import ast,collections,io,itertools,json,math,struct,zipfile
from pathlib import Path
from katatank.duel_course_review import H,inside,read,need
from katatank.duel_ray_receipt import numeric
from katatank.duel_fresh_search_receipt import dist,gzip_data
from katatank.duel_forked_training_receipt import totals
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-r73-response-and-representation-v1'
def verify_files(root,m):
 ff={}
 for k,v in m['artifacts'].items():
  p=inside(root,v['file']);need(H(p.read_bytes())==v['sha256'],'changed '+k);ff[k]=p
 return ff
def response(f):
 reg=read(f['response_reg']);first=read(f['failed_reg']);re=read(f['response_report']);ind=read(f['response_replay'])
 need({k:v for k,v in reg.items() if k!='source'}=={k:v for k,v in first.items() if k!='source'} and reg['source']['dirty'] is False and first['source']!=reg['source'] and reg['budget']==8 and reg['depth']==2 and reg['horizon']==12 and reg['checkpoint_sha']==H(f['init'].read_bytes()),'not matched retry')
 need(re['registration_sha']==H(f['response_reg'].read_bytes()) and ind['report_sha']==H(f['response_report'].read_bytes()) and re['maps']==len(reg['maps'])==4 and re['roots']==len(re['facts'])==12 and re['root_labels']==16,'wrong response trace scope')
 mp={z['map_sha']:z['index'] for z in reg['maps']};need(len(mp)==4,'map duplicate');out=collections.defaultdict(collections.Counter);ks=set()
 for q in re['facts']:
  i=mp[q['map']];s=q['seat'];t=q['root']['tick'];base=f['response_reg'].parent/f'{i}-{s}';need((i,s,t) not in ks and s in (0,1) and t>=60 and len(q['arms'])==2,'duplicated root');ks.add((i,s,t));own={}
  for z in q['arms']:
   a=z['arm'];need(a not in own and a in ('joint','conditioned-exact') and z['budget']==8 and z['depth']==2 and 0<z['roots']<=12 and not z['terminal'] and z['points'] is None,'bounded not a win');d=base/(str(t)+'-'+a);p=d/'own-labels.npz';tr=d/'trace.json.gz';need(H(p.read_bytes())==z['own_labels_sha'] and H(tr.read_bytes())==z['trace_sha'] and read(d/'report.json')==z,'branch bytes')
   x=json.loads(gzip_data(tr));n=z['roots'];need(len(x['actual'])==len(x['tree'])==n and n*8==z['own_visits'],'root budget')
   raw=numeric(p,'search_visits',(n,37),'<i4','i');ys=numeric(p,'chosen',(n,),'<i8','q');legal=numeric(p,'legal',(n,37),'|b1','?');qr=numeric(p,'target_int16',(n,37),'<i2','h');probs=numeric(p,'target_normalized',(n,37),'<f8','d');ticks=numeric(p,'tick',(n,),'<i8','q')
   A=out[a];A['roots']+=1;A['actual']+=n;A['first_injury']+=z['stop_reason']=='first-own-injury';A['pre_window']+=z['preown_window'];A['terminal_games']+=bool(z['terminal']);A['first_covered']+=(z['root_response_covered'] or False);A['first_exact']+=(z['root_exact_response_match'] or False)
   for k,(e,b) in enumerate(zip(x['actual'],x['tree'])):
    need(ticks[k]==e['tick']==b['tick']==t+4*k and ys[k]==e['chosen']==b['chosen'] and legal[k][ys[k]],'own behavior')
    h=collections.Counter();need(sum(v for act,v in b['joint'])==8,'not eight actual visits')
    for act,v in b['joint']:
     need(len(act)==2 and v>0 and (act[1-s]==-1 if a=='conditioned-exact' else 0<=act[1-s]<37),'wrong opponent conditioning semantics');h[act[s]]+=v
    need(tuple(h[x] for x in range(37))==raw[k] and abs(sum(raw[k])-8)==0,'bad root margins')
    dist(probs[k],legal[k]);need(max(abs(x-y) for x,y in zip(probs[k],totals(qr[k])))<1e-12,'bad target')
    need(bool(e['request'])==is_fire(ys[k]) and e['search_ms']>=0 and math.isfinite(e['search_ms']),'unbound request/clock')
    A['over100']+=e['search_ms']>100;A['emissions']+=e['emitted'];A['requests']+=e['request'];A['own_windows']+=bool(e['legal_fire_ids']);A['enemy_outside_v3']+=not e['enemy_nearest_v3_legal']
    if a=='conditioned-exact':
     need(b['opponent_marginal'] is None and e['exact_response_match'] is True,'cannot invent opposing labels')
     A['offer_nodes']+=len(b['conditional_offers']);A['offer_outside']+=sum(not v['nearest_v3_legal'] for v in b['conditional_offers']);A['edges']+=len(b['conditional_edges'])
   own[a]=ys
 need(all(out[a]['roots']==12 and out[a]['actual']==re['arms'][a]['actual_decisions'] and out[a]['over100']==re['arms'][a]['over100'] for a in out) and sum(t['actual'] for t in out.values())==ind['counts']['actual_and_target_rows'] and ind['counts']['independent_full_initial_tree_reruns']==24 and out['conditioned-exact']['offer_nodes']==ind['counts']['exact_conditioned_offers'] and out['conditioned-exact']['edges']==ind['counts']['exact_conditioned_edges'],'incomplete independent review')
 return {k:dict(v) for k,v in out.items()}
def array_bytes(p,key,shape,dtype):
 with zipfile.ZipFile(p) as z:
  m=z.getinfo(key+'.npy');need(m.file_size<15_000_000,'diagnostic array too large');raw=z.read(m)
 need(raw[:8]==b'\x93NUMPY\x01\x00','header');n=struct.unpack('<H',raw[8:10])[0];need(ast.literal_eval(raw[10:10+n].decode().strip())==dict(descr=dtype,fortran_order=False,shape=shape),'dtype')
 return raw[10+n:]
def representation(f):
 z=read(f['enc_report']);s=read(f['enc_states']);p=f['enc_features'];n=len(s);need(n==z['unique_encoded']==239 and z['eligible_before_damage']==494 and z['all_replayed_battle_decisions']==728 and z['plan_sha']==H(f['motion_reg'].read_bytes()) and z['report_sha']==H(f['motion_report'].read_bytes()),'foreign diagnostic')
 batches=[]
 for key,shape,dtype in [('spatial',(n,40,19,19),'<f4'),('global_input',(n,143),'<f4'),('legal',(n,37),'|b1'),('cell',(n,),'<i8'),('prep',(n,),'|b1')]:
  b=array_bytes(p,key,shape,dtype);need(len(b)%n==0,'array bytes');sz=len(b)//n;batches.append([b[k:k+sz] for k in range(0,len(b),sz)])
 groups=collections.defaultdict(list)
 for i,(r,b) in enumerate(zip(s,zip(*batches))):
  spatial,globals_,leg,cell,prep=b;need(H(b''.join(b))==r['full'] and H(leg)==r['mask'] and H(spatial+leg+cell)==r['raster_mask'],'encoded state fingerprint');groups[r['mask']].append(i)
 pairs=[];same=[]
 for ids in groups.values():
  for i,j in itertools.combinations(ids,2):
   a=s[i]['bearing'];b=s[j]['bearing']
   if a*b<0 and min(abs(a),abs(b))>=.18:
    pairs.append((i,j))
    if s[i]['raster_mask']==s[j]['raster_mask']:same.append((i,j))
 need(len(pairs)==z['opposite_bearing_same_mask_pairs']==6400 and len(same)==z['opposite_bearing_same_raster_and_mask_pairs']==27 and len({a['full'] for a in s})==n,'not verified pair counts')
 result={}
 for name in ('init','historical','own'):
  fp=f['enc_'+name];need(z['models'][name]['sha']==H(f['model_'+name].read_bytes()),'different weight')
  logits=numeric(fp,'logits',(n,37),'<f4','f');ch=numeric(fp,'chosen',(n,),'<i8','q');cf=numeric(fp,'counterfactual_argmax',(n,),'<i8','q')
  need(all(max((k for k,v in enumerate(mask) if v),key=row.__getitem__)==c for row,mask,c in zip(logits,batches[2],ch)),'masked model rank')
  result[name]=dict(actual_distinct=len(set(ch)),opposite_same=sum(ch[a]==ch[b] for a,b in pairs),same_raster_opposite_same=sum(ch[a]==ch[b] for a,b in same),frozen_unit_probe_changed=sum(a!=b for a,b in zip(ch,cf)),reported_numeric_rank=z['models_diagnostic'][name]['rank'],reported_global_contribution=z['models_diagnostic'][name]['global_projection'])
 return dict(encoded=n,pairs=len(pairs),same_raster_and_mask=len(same),exact_duplicate_full_inputs=0,models=result)
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R73ResponseRepresentation' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);r=response(f);e=representation(f)
 return dict(schema='katatank-r73-diagnostic-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(response=r,representation=e),scope='Retrospective roots for offline algorithm diagnosis, current real public response. No current external wins, no full-deployment clock or general nonalias proof. Relative bearing and prior teacher motion are descriptive, not policy visits.',may_promote=False,open=[dict(id='REPRESENTATION_ORDER_AND_RESPONSE_HORIZON',diagnosis='Exact public response replacement restored opponent coverage but not useful short-window behavior; actual search violated 100ms. On distinct full inputs with opposite bearing the original initial and new own-trained networks chose a single legal action. Exact full-input collision was not found in the diagnostic panel. A frozen one-unit scale probe did not resolve their ordering.',acceptance='Pre-register original initialization matched input-unit adaptation and true P/V/TD targets, plus separate multi-step reachability probes on fresh public states. Document causal isolation, data and model compatibility, strict clock and new complete games. Change no safety guarantee to improve appearance.')])
