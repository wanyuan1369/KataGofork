"""Exact full-game R197 variable-cap data accounting; independent physical/NN replay is mandatory.
No strict deployment win, no supervised opponent actions; no claim that the arcade bridge is Go."""
import ast,collections,io,json,math,struct,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r197-actual-natural-generation-v1'
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def npy(z,name,shape,dtype):
 b=z.read(name+'.npy');need(b[:8]==b'\x93NUMPY\x01\x00','typed numpy v1 storage')
 n=struct.unpack_from('<H',b,8)[0];need(ast.literal_eval(b[10:10+n].decode().strip())==dict(descr=dtype,fortran_order=False,shape=shape),'typed '+name)
 return b[10+n:]
def arrays(b,n):
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  seat=struct.unpack('<'+'h'*n,npy(z,'seat',(n,),'<i2'))
  ids=npy(z,'row_id',(n,),'<U64').decode('utf-32-le');ids=[ids[i:i+64] for i in range(0,len(ids),64)]
  chosen=struct.unpack('<'+'h'*n,npy(z,'chosen',(n,),'<i2'))
  visits=struct.unpack('<'+'i'*(n*97),npy(z,'search_visits',(n,97),'<i4'))
  mask=npy(z,'legal',(n,97),'|b1')
  target=struct.unpack('<'+'h'*(n*97),npy(z,'target_int16',(n,97),'<i2'))
  return seat,ids,chosen,[visits[97*i:97*(i+1)]for i in range(n)],[mask[97*i:97*(i+1)]for i in range(n)],[target[97*i:97*(i+1)]for i in range(n)]
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));g=m.get('generation')
 need(m['schema']==SCHEMA and g in (0,1) and m['id']=='R197ActualGeneration'+str(g) and m['parent_receipt_sha256']==parent,'basis')
 f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 reg,a,pre,review,gm,s=(read(f[k])for k in ('reg','auth','pre','independent','generation','cause'))
 need(reg['source']==pre['source']==gm['source'] and reg['source']['script_sha']==h('generator') and reg['map_registration_sha']==h('map_reg') and reg['maps_sha']==h('maps') and pre['registration_sha']==gm['registration_sha']==review['registration_sha']==a['registration_sha']==s['registration_sha']==h('reg') and pre['approved_generator'] is True and pre['geometry_overlap']==0,'actual frozen source, map overlap and independent prerequisite')
 need(a['approved'] is True and a['generation']==g and a['independent_sha']==h('pre') and gm['authorization_sha']==review['authorization_sha']==h('auth') and review['independent_pass'] is True and review['generation']==gm['generation']==s['generation']==g and review['manifest_sha']==s['generation_manifest_sha']==h('generation'),'exact generation authorization and independent proof')
 p=gm['producer'];need(review['producer']==a['producer']['identity']==p and h('producer')==a['producer']['sha']==p['checkpoint_sha']==gm['producer_checkpoint_sha'] and p['model_fp']==gm['producer_fp']==a['producer']['fp'],'actual frozen producer')
 if g==0:need(p['producer_kind']=='raw' and p['swa_n']==0 and p['checkpoint_sha']==reg['initial_parent']['sha'],'original P0 raw')
 else:
  x=read(f['previous_learner']);pr=read(f['previous_independent']);pp=a['producer']
  need(p['producer_kind']=='swa' and p['swa_n']>0 and pp['kind']=='swa' and h('previous_generation')==pp['generation0_manifest_sha'] and h('previous_learner')==pp['learner_report_sha'] and h('previous_independent')==pp['training_receipt_sha'] and pr['status']=='PASS_FIXED_G0_COMPLETE_12_ACTUAL_CLI_EXTERNAL_ADMISSION' and pr['original_report_sha']==h('previous_learner') and pr['generation_manifest_sha']==h('previous_generation') and x['candidate_sha']==pr['actual_checkpoint']['candidate_sha']==p['checkpoint_sha'] and x['next_producer_fp']==p['model_fp'] and x['after']['swa_n']==p['swa_n'] and x['after']['samples']==p['samples'],'G1 needs independently reviewed actual successor SWA')
 roster=[q for q in reg['keys'] if q['generation']==g];need(len(roster)==len(gm['games'])==len(review['facts'])==len(s['facts'])==12 and gm['all_natural'] is True and gm['training_admission'] is False and len({q['map_sha']for q in roster})==4,'fixed complete natural cohort')
 need(sum(q['kind']=='self' for q in roster)==4 and {q['hero']for q in roster if q['kind']=='raw'}=={0,1},'four mixed maps each with both owned seats vs raw and one self')
 fire=list(range(8,97,2));C=collections.Counter();R=collections.Counter();allids=set();facts=[];seen=set();pfx=f'r197-generation/g{g}/'
 with zipfile.ZipFile(f['archive']) as z:
  for k,v in [('registration.json','reg'),('map-registration.json','map_reg'),('maps.json','maps'),('generate.py','generator'),(f'authorization-g{g}.json','auth'),(f'g{g}/generation-manifest.json','generation'),(f'g{g}/scope-cause-receipt.json','cause')]:
   need(H(z.read('r197-generation/'+k))==h(v),'archived '+k)
  for key,gm0,ind,sc in zip(roster,gm['games'],review['facts'],s['facts']):
   tag=key['key'];d=pfx+tag+'/';seats=[0,1] if key['kind']=='self' else [key['hero']]
   rb=z.read(d+'receipt.json');r=json.loads(rb)
   need(tag not in seen and r['key']==gm0['key']==ind['key']==sc['key']==key and r['game_key']==gm0['game_key']==ind['game_key']==tag and r['source']==gm['source'] and r['producer']==ind['producer']==p and r['registration_sha']==h('reg') and r['authorization_sha']==h('auth'),'fixed key and real source')
   seen.add(tag)
   need(H(rb)==gm0['receipt_sha']==review['approved_receipts'][tag]==ind['receipt_sha']==sc['receipt_sha'] and r['terminal'] is True and r['learner_admission'] is False and r['effective_area']==361 and r['root_files']==gm0['root_files'] and r['rows']==r['roots']*len(seats),'genuine full registered game')
   for fn,k2 in [('learner.npz','learner_sha'),('td.npy','td_sha'),(r['tape_file'],'tape_sha')]:
    need(H(z.read(d+fn))==gm0[k2]==ind[k2]==r[k2],'merged real training artifact '+fn)
   tape=[json.loads(x)for x in z.read(d+r['tape_file']).splitlines()];need(len(tape)==len(r['root_files'])==r['roots'],'complete action tape')
   prev=r['initial_sha'];ids=[];cc=collections.Counter();shots=[0,0];events=[];last=None
   for j,(fo,t) in enumerate(zip(r['root_files'],tape)):
    need(fo['npz']==f'{j:04d}.npz' and fo['json']==f'{j:04d}.json','ordered root file')
    a0=z.read(d+fo['json']);b0=z.read(d+fo['npz']);q=json.loads(a0);cfg=q['config'];cheap=q['cap_draw']<.75;budget=2 if cheap else 12
    need(H(a0)==fo['json_sha'] and H(b0)==fo['npz_sha']==q['row_sha'] and q['real_seats']==seats and q['producer']==p and q['tick']==4*j and q['before_sha']==prev and all(q[k]==value for k,value in t.items()),'complete exact root/play tape')
    need(0<=q['cap_draw']<1 and cfg['cheap']==cheap and cfg['budget']==budget and cfg['base_weight']==(0 if cheap else 1) and cfg['noise']!=cheap and cfg['depth']==1 and cfg['cpuct']==1.1 and cfg['root_fpu_reduction']==(.2 if cheap else 0.) and cfg['coverage']==('baseline'if cheap else 'upstream-selfplay1-coverage-diagnostic') and (not cheap or cfg['root_temperature']==1),'frozen cap randomization and search defaults')
    prev=q['after_sha'];last=q;events+=q['events'];shots=[x+y for x,y in zip(shots,q['emitted'])]
    seat,rids,chosen,vv,mm,tt=arrays(b0,len(seats));need(list(seat)==seats and all(x>=0 for x in chosen),'actual owned seat only')
    joint={tuple(act):n for act,n in q['joint']};need(len(joint)==len(q['joint']) and sum(joint.values())==budget and all(n>0 for n in joint.values()) and all(all(0<=act[i]<97 if i in seats else act[i]==-1 for i in (0,1))for act in joint) and ((tuple(q['chosen_ids'])in joint)==q['actual_joint_visited']),'real conditional or joint root visits; actual pair unvisited fact preserved')
    for i,rid,v,m0,tar,ch in zip(seats,rids,vv,mm,tt,chosen):
     marg=collections.Counter()
     for act,n in joint.items():marg[act[i]]+=n
     rootid=H(canon(dict(scope='R197-generation-row-v1',generation=g,game=tag,map=key['map_sha'],seed=key['seed'],seat=i,tick=q['tick'],producer=p,root=q['before_sha'])))
     need(rid==rootid and rid not in allids and ch==q['chosen_ids'][i] and marg[ch]>0 and tuple(marg[x]for x in range(97))==v and all(x in (0,1)for x in m0) and all((n>=0 and u>=0 and (m0[x] or not(n or u))) for x,(n,u) in enumerate(zip(v,tar))),'true unique own marginal rows and independently sampled legal support')
     ids.append(rid);allids.add(rid);kat='cheap' if cheap else 'full';cc[kat+'_rows']+=1;cc['fire_legal_rows']+=any(m0[x]for x in fire);cc['fire_visit_rows']+=any(v[x]for x in fire);cc['fire_visits']+=sum(v[x]for x in fire)
    need(math.isfinite(q['search_ms']) and q['search_ms']>=0 and math.isfinite(q['response_ms']) and q['response_ms']>=0,'actual timing')
    cc.update(roots=1,rows=len(seats),joint_visits=budget,seat_visits=len(seats)*budget,edges=len(q['children']),actual_joint_not_visited=int(not q['actual_joint_visited']),search_over100=int(q['search_ms']>100),response_over100=int(q['response_ms']>100))
   cc['frames']=r['terminal_tick'];need(last is not None and prev==r['terminal_sha']==ind['terminal_sha']==gm0['terminal_sha'] and ids==r['row_ids'] and H(canon(ids))==ind['row_ids_sha'] and shots==r['shots']==ind['shots']==sc['shots'] and events==r['events'],'natural terminal, row identities, actual shot/events')
   hits=[sum(x['owner']==i and x['victim']!=i for x in events)for i in (0,1)];selfhits=[sum(x['owner']==x['victim']==i for x in events)for i in (0,1)]
   need(hits==r['hits']==ind['hits']==sc['hits'] and selfhits==r['selfhits']==ind['selfhits']==sc['selfhits'] and {k:cc[k]for k in review['counts']}=={k:ind[k]for k in review['counts']} and r['terminal_points']==ind['terminal_points']==sc['points'],'independent physical event and root accounting')
   C.update(cc)
   if key['kind']=='raw':
    i=key['hero'];pts=r['terminal_points'];hp=last['hp_after'];e=1-i;cause=hp[i]>0 and hp[e]<=0 and selfhits[e]==selfhits[i]==0 and last['storm_after'][e]==0 and any(x['owner']==i and x['victim']==e for x in last['events'])
    actual_win=pts[i]==100;R.update(games=1,score100=int(actual_win),net_active=int(actual_win and cause),loss=int(pts[i]==0),draw=int(pts[i]==50),shots=shots[i],hits=hits[i],selfhits=selfhits[i])
   facts.append(dict(key=tag,points=r['terminal_points'],cause=sc['cause'],roots=cc['roots'],rows=cc['rows'],search_over100=cc['search_over100'],response_over100=cc['response_over100'],shots=shots,hits=hits,selfhits=selfhits))
 need(len(allids)==gm['rows']==review['unique_rows']==C['rows'] and C['roots']==gm['roots'] and {k:C[k]for k in review['counts']}==review['counts'] and len(seen)==12,'all independent rows and cohort')
 need(R['games']==8 and R['score100']==s['counts'].get('raw_hero_score100',0) and R['net_active']==s['counts'].get('raw_hero_pure_active_win',0) and R['shots']==s['counts'].get('raw_hero_shots',0) and R['hits']==s['counts'].get('raw_hero_hits',0) and R['selfhits']==s['counts'].get('raw_hero_selfhit',0),'actual native raw course result classes')
 return dict(schema='katatank-r197-actual-natural-generation-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(generation=g,producer=p,registered=12,own_self_games=4,raw_conditioned=dict(R),counts={k:C[k]for k in review['counts']},all_results=facts,strict_deployment_accepted=0),scope='Original-C complete natural own virtual 2P training data; actual fixed raw responder public inputs. Independent full original physics/public NN/actual root reviews. Original Rand cheap/full 2/12 from 100/600 at .75, per-root shared cap; no tree reuse, local area361 adaptation. Seat-wise independent behavior may produce unvisited actual pairs; raw side has no labels. Offline over-time not strict wins, no Baby and no automatic promotion.',may_promote=False,open=[dict(id='ORIGINAL_LIVE_GENERATION_LEARNING',diagnosis='Actual complete natural roots and genuine self/raw owned-seat PVT with independent C evidence. Offline raw active wins are not deployed model strength; use only independently admitted weighted writer/learner and genuine successor checkpoint.',acceptance='Preserve all original cheap/full fields, separate surprise weights and true writer/Rand exposure identities from original visits, exact optimizer/SWA continuation across generations. Evaluate frozen P0/P1/P2 on distinct paired ordinary sealed maps with strict timing and complete terminal evidence. No raw opponent action supervision.')])
