"""R74 source-versioned failure receipts: one input unit and reachable movement.
Full timed own-process matches and bounded offline probes are separate."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,inside,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_bridge_receipt import is_fire
from katatank.duel_ray_receipt import numeric
from katatank.duel_fresh_search_receipt import gzip_data,dist
from katatank.duel_forked_training_receipt import totals
SCHEMA='katatank-r74-unit-matched-and-reach-v1'
def unit(f):
 reg=read(f['unit_reg']);sumr=read(f['unit_summary']);order=read(f['unit_order']);maps=read(f['unit_maps']);src=read(f['search_reg']);before=read(f['old_fit'])
 need(H(f['unit_reg'].read_bytes())==sumr['registration_sha'] and H(f['unit_maps'].read_bytes())==reg['test_file_sha']==sumr['test_file_sha'] and H(f['unit_order'].read_bytes())==reg['sample_order_sha']==sumr['sample_order_sha'] and reg['seed']==711228 and reg['steps']==len(order)==402 and reg['batch']==8 and reg['lr_scale']==1.0 and sumr['common_labels_bitwise_equal'] is True and sumr['initial_tensors_equal'] is True,'unmatched unit ablation')
 need(H(f['search_reg'].read_bytes())==reg['search_registration_sha'] and H(f['search_report'].read_bytes())==reg['search_report_sha'],'not declared historical own labels')
 geo=[H(json.dumps(x['map'],sort_keys=True,separators=(',',':')).encode()) for x in maps];need(len(set(geo))==8 and geo==reg['map_hashes']==sumr['test_map_sha'] and not set(geo)&{x['map_sha'] for x in src['plans']},'same heldout map')
 proof=read(f['raw_proof']);other=read(f['unit128_proof']);need(proof==sumr['source_proofs']['raw'] and other==sumr['source_proofs']['unit128'] and len(proof)==len(other)==4 and sum(x['rows'] for x in proof)==3188 and all(x['bitwise_other_fields'] and x['old_values14']==x['new_values14']==[20.0] and y==dict(x,new_values14=[.15625]) for x,y in zip(proof,other)),'single-unit data verification')
 fits={};all_arms={};keys=set()
 for arm in ('raw','unit128'):
  q=read(f[arm+'_fit']);r=read(f[arm+'_report']);need(H(f[arm+'_fit'].read_bytes())==r['fit_sha'] and H(f[arm+'_report'].read_bytes())==sumr['report_sha'][arm] and r['source']==reg['source']==q['source'] and r['registration_sha']==q['registration_sha']==sumr['registration_sha'] and q['order_sha']==sumr['sample_order_sha'] and q['arm']==arm and q['full_resume'] is True,'detached update')
  ck={'initial':H(f[arm+'_init'].read_bytes()),'trained':H(f[arm+'_trained'].read_bytes())};need(q['init_sha']==ck['initial'] and q['candidate_sha']==ck['trained'] and len(q['steps'])==len(order) and q['before']['samples']==q['before']['swa_count']==0 and q['after']['samples']==q['sample_count']==3216 and q['fire_sample_count']==26,'bad actual budget')
  draws=set();seen=collections.Counter()
  for i,(step,z) in enumerate(zip(q['steps'],order)):
   j=z[0];rows=z[1];need(step['step']==i+1 and step['game']==j and step['rows']==rows and len(rows)==8 and all(0<=v<proof[j]['rows'] for v in rows) and step['metrics']['samples']==8*(i+1) and math.isfinite(step['metrics']['loss_sum']),'wrong update order');draws.update((j,k) for k in rows);seen['fire']+=step['fire_rows']
  need(len(draws)==3188 and seen['fire']==26,'missing rows/fire samples')
  d=q['blocks'][-1]['diag'];need(len(d['chosen'])==239 and d['actions']=={'33':239} and d['max_reconstruct_error']<1e-6 and d['opposite_pairs']==6400,'misstated model-output panel')
  fits[arm]=dict(init_tensor_hash=q['init_tensor_sha'],before=q['before']['raw'],after=q['after']['raw'],rank=d['rank'],opposite_same_order=d['opposite_same_order'],actions=d['actions'],field14_L2=d['field14_median_projection_L2'],pose_L2=d['pose_median_projection_L2'],candidate=ck['trained'])
  counts=collections.defaultdict(collections.Counter)
  for g in r['facts']:
   i=g['index'];s=g['seat'];stage=g['stage'];key=(arm,stage,i,s);need(key not in keys and stage in ck and g['model_sha']==ck[stage] and i in range(8) and s in (0,1) and g['map']==geo[i] and g['game_seed']==maps[i]['seed'],'foreign map/weights');keys.add(key)
   pref=f'{stage}-{i}-{s}';a=f[arm+'_report'].parent;t=a/(pref+'-tape.json');u=a/(pref+'-funnel.json');need(H(t.read_bytes())==g['tape_sha'] and H(u.read_bytes())==g['funnel_sha'],'tape changed');tape=read(t);fu=read(u);need(len(tape)==len(fu)==(g['tick']+3)//4 and all(x[0]==y['tick']==4*k and bool(x[1][s].get('fire',False))==bool(y['request']) for k,(x,y) in enumerate(zip(tape,fu))),'game missing action')
   late=[y['tick'] for y in fu if y['decision_ms']>100];need(all(math.isfinite(y['decision_ms']) and y['decision_ms']>=0 for y in fu) and g['timeout_ticks']==late and g['valid']==(not late) and abs(g['decision_ms']['max']-max(y['decision_ms'] for y in fu))<1e-8,'local elapsed invalid')
   ev=g['events'];first=min((x['tick'] for x in ev if x['victim']==s and x['owner']!=s),default=None);pre=[y for y in fu if y['tick']>=60 and (first is None or y['tick']<=first)]
   need(g['first_enemy']==first and g['pre_enemy_decisions']==len(pre) and g['pre_enemy_certified']==sum(bool(y['legal_fire_ids']) for y in pre) and sum(y['emitted'] for y in fu)==g['shots'] and sum(x['owner']==s and x['victim']!=s for x in ev)==g['hits'] and sum(x['owner']==x['victim']==s for x in ev)==g['self_hits'],'bad event aggregates')
   z=counts[stage];z['attempts']+=1;z['local_valid']+=g['valid'];z['loss']+=g['valid'] and g['score']==0;z['win']+=g['valid'] and g['score']==100;z['shots']+=g['shots'];z['hits']+=g['hits'];z['selfhits']+=g['self_hits'];z['pre_decisions']+=len(pre);z['pre_windows']+=sum(bool(y['legal_fire_ids']) for y in pre);z['peak_ms']=max(z['peak_ms'],g['decision_ms']['max'])
  for st,z in counts.items():all_arms[arm+'-'+st]=dict(z)
 need(len(keys)==64 and len({v['init_tensor_hash'] for v in fits.values()})==1 and fits['raw']['after']==before['after']['raw'] and all_arms['unit128-trained']['local_valid']==16,'not actual controlled ablation')
 return dict(fits=fits,arms=all_arms,full_label_rows=sum(x['rows'] for x in proof),presentation=3216,actual_fire_presentations=26,strict_scope='local own policy calculation only; compiler/startup separately timed, no arena IPC or remote resource proof')
def reach(f):
 reg=read(f['reach_reg']);r=read(f['reach_report']);audit=read(f['reach_replay']);need(H(f['reach_reg'].read_bytes())==r['registration_sha']==audit['registration_sha'] and reg['checkpoint_sha']==H(f['init'].read_bytes()) and reg['budget']==8 and reg['depth']==2 and reg['horizon']==12 and r['roots']==len(r['facts'])==12 and r['root_labels']==16,'wrong matched reachability')
 mp={x['map_sha']:x['index'] for x in reg['maps']};need(len(mp)==4,'independent geometries')
 rs={(v['map'],v['seat'],v['tick'],v['arm']):v for v in audit['rows']};need(len(rs)==len(audit['rows'])==36,'missing replay root')
 out=collections.defaultdict(collections.Counter);seen=set()
 for j in r['facts']:
  mpid=j['map'];s=j['seat'];tick=j['root']['tick'];i=mp[mpid];need((mpid,s,tick) not in seen,'duplicate root');seen.add((mpid,s,tick))
  for a in j['arms']:
   arm=a['arm'];b=rs[(mpid,s,tick,arm)];p=f['reach_reg'].parent/f'{i}-{s}'/f'{tick}-{arm}';z=p/'trace.json.gz';need(H(z.read_bytes())==a['trace_sha']==b['trace_sha'] and a==read(p/'report.json') and a['terminal'] is False and a['points'] is None,'foreign bounded result')
   x=json.loads(gzip_data(z));steps=len(x['actual']);need(steps==a['roots']==b['steps'] and all(v['tick']==tick+4*k for k,v in enumerate(x['actual'])) and 0<steps<=12,'truncated reachability')
   g=out[arm];g['roots']+=1;g['steps']+=steps;g['strict_preinjury_hit_roots']+=bool(b['strict_hit_before_damage']);g['root_windows']+=bool(b['windows']);g['hits']+=a['hits'];g['emitted']+=a['emitted'];g['selfhits']+=a['self_hits'];g['first_injury']+=a['stop_reason']=='first-own-injury'
   ev=[h for v in x['actual'] for h in v['events']];hit=[h['tick'] for h in ev if h['owner']==s and h['victim']!=s];inj=[h['tick'] for h in ev if h['victim']==s];need(len(hit)==a['hits'] and sum(v['emitted'] for v in x['actual'])==a['emitted'] and bool(hit and (not inj or min(hit)<min(inj)))==b['strict_hit_before_damage'],'strict earlier event tick')
   if arm=='beam':
    edges=x['tree']['edges'];need(len(edges)==a['nodes']==b['nodes_verified'] and not a['exhaustive'] and a['over100'] is None,'exhaustivity or clock overclaim')
    g['enumerated_edges']+=len(edges);g['pruned']+=a['pruned'];g['max_depth']=max(g['max_depth'],a['depth_actual'])
   else:
    n=steps;data=p/'own-labels.npz';need(H(data.read_bytes())==a['own_labels_sha'],'changed MCTS labels');vv=numeric(data,'search_visits',(n,37),'<i4','i');lk=numeric(data,'legal',(n,37),'|b1','?');qq=numeric(data,'target_normalized',(n,37),'<f8','d')
    for k,z in enumerate(x['actual']):
     need(sum(vv[k])==8 and lk[k][z['chosen']] and all(w==0 or lk[k][a] for a,w in enumerate(vv[k])),'bad original search budget');dist(qq[k],lk[k]);g['over100']+=z['search_ms']>100
    need(a['over100']==sum(z['search_ms']>100 for z in x['actual']),'wrong offline clock')
 need(len(seen)==12 and out['beam']['enumerated_edges']==2486 and out['beam']['steps']==88 and out['beam']['strict_preinjury_hit_roots']==2 and out['joint']['steps']==out['conditioned-exact']['steps']==79,'not complete registered experiment')
 return {k:dict(v) for k,v in out.items()}
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R74UnitAndReach' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m)
 return dict(schema='katatank-r74-matched-diagnostics-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(unit=unit(f),reach=reach(f)),scope='Fresh one-unit normalization control using same historical own-search targets, complete local timed own-process evaluation; separate bounded offline exact-response and beam paths with explicit pruning. No standard Baby or general solvability proof.',may_promote=False,open=[dict(id='REACHABLE_WINDOW_SEARCH_TARGETS',diagnosis='A matched one-field unit adaptation restored some rank but not actual policy action diversity or wins. Three new beam paths have real certified windows and paired MCTS did not reach them; beam is not exhaustive, is not timed deployment, and only two earlier-hit paths precede injury strictly.',acceptance='In separately registered self-generated courses, compare actual original-reference joint policy visits with versus without a lawful movement proposal or prior initialization. Measure real full terminal policy/value/TD labels, preserve losing/no-window cases. Do not train on beam instructions as if they were search visits or use these diagnostic maps in independent acceptance. Record full independent local timing and true external opposition only after course strength transfers.')])
