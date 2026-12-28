"""Observe (never promote): verify all initial roster keys, fixed checkpoint,
valid trajectories/timing and both training and ordinary outcomes independently.
"""
import collections,hashlib,json,re
from pathlib import Path
from katatank.duel_course_review import H,read,inside,need
from katatank.duel_development_roster import require,SCOPE
SCHEMA='katatank-six-complete-standard-native-arms-v1'
def outcome(x):return 'win' if x==100 else 'draw' if x==50 else 'loss' if x==0 else None
def native_stats(rows,safety,reg,arm,tapes):
 val={};peak=[];fails=[];c=collections.Counter();sc=collections.Counter()
 seen={(z['map'],z['seat']):z for z in safety['details']}
 need(len(rows)==16==safety['games']==len(seen),'denominator');keys=[[r['map_sha256'],r['seat'],r['seed'],r['setup_sha256']] for r in rows];need(keys==reg['roster'],'different spawn setup')
 for r in rows:
  g,h=r['map_sha256'],r['seat'];key=(g,r['setup_sha256'],r['seed'],h);need(key not in val and r['source']==reg['source'] and not r['source']['dirty'] and r['model_sha256']==reg['models'][arm]['sha'] and not r['profile_ablation'] and g not in r['trained_geometry'],'identity/overlap')
  v=seen[g,h];res=r['outcome'];val[key]=res;c[res]+=1
  if res=='invalid':
   need(not v['valid'] and r['invalid'] is not None,'ignored timeout');fails.append(dict(map=g,seat=h,error=r['invalid']));continue
  need(v['valid'] and v['outcome']==res and res in ('win','draw','loss') and r['native_fallback_frames']==0 and r['opponent']==reg['opponent'] and r['opponent']['native'] and r['opponent']['clock'] and r['invalid'] is None and max(r['peak_ms'])<=100,'downgrade, timeout, or score')
  p=tapes/(g+'-'+str(h)+'.json');b=p.read_bytes();need(H(b)==r['tape_file_sha256'],'actual tape SHA');a=json.loads(b);hh=hashlib.sha256()
  for tick,acts in a:hh.update(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n')
  need(hh.hexdigest()==r['trace_sha256'] and [tick for tick,_ in a]==list(range(0,r['tick'],4)) and r['calls']==[len(a),len(a)],'joint trajectory or calls')
  sc.update(dict(requests=sum(bool(move[h].get('fire')) for _,move in a),shots=v['own_shots'],hits=len(v['hit_opponent_events']),self_hits=len(v['self_hit_events'])));peak.append(r['peak_ms'][h])
 r=require(SCOPE,val.keys());need(r['registered_original_starts'] and safety['valid']==len(peak) and {k:n for k,n in c.items() if k!='invalid'}==safety['WDL'] and all(sc[k]==safety[j] for k,j in [('shots','own_shots'),('hits','hits_on_opponent'),('self_hits','self_hits')]),'unreviewed roster or bad summary')
 return val,dict(outcomes=dict(c),valid=len(peak),metrics=dict(sc),own_timeouts=sum(x['seat']==x['error']['seat'] for x in fails),other_timeouts=sum(x['seat']!=x['error']['seat'] for x in fails),peak_valid_hero_ms=max(peak) if peak else None)
def run(root,manifest,parent):
 m=read(manifest);need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch(r'[A-Za-z0-9-]{1,50}',m['id']),'basis');p={}
 for k,z in m['artifacts'].items():
  f=inside(root,z['file']);need(H(f.read_bytes())==z['sha256'],'modified '+k);p[k]=f
 reg=read(p['registration']);tr=read(p['training']);obs=read(p['reported']);need(H(p['training'].read_bytes())==reg['model_report_sha'] and not reg['source']['dirty'] and not reg['new_sealed_holdout_opened'] and obs['registration_sha']==H(p['registration'].read_bytes()) and not obs['promote'] and obs['total']==96,'scope')
 arms={(s+'-'+str(n)) for n in (617,122803,671228) for s in ('old','mixed')};need(set(reg['models'])==set(obs['models'])==arms and len(tr['models'])==6 and {q['mode']+'-'+str(q['seed']) for q in tr['models']}==arms,'pre-registered six seeds');rows={};facts={}
 expect={'registration','training','reported'}
 for k in sorted(arms):
  expect.update(k+t for t in ('log','safety','checkpoint'));log=p[k+'log'];safe=read(p[k+'safety']);sig=H(p[k+'checkpoint'].read_bytes());sub=next(x for x in tr['models'] if x['mode']+'-'+str(x['seed'])==k)
  need(sub['full_resume_verified'] and sig==sub['checkpoint_sha']==reg['models'][k]['sha'] and sub['raw_fingerprint']==reg['models'][k]['raw'] and safe['source_eval_sha256']==H(log.read_bytes()),'model and safety registration')
  rows[k],facts[k]=native_stats([json.loads(x) for x in log.read_bytes().splitlines()],safe,reg,k,Path(str(log)+'.tapes'))
  need(facts[k]['outcomes']==obs['models'][k]['outcomes'] and facts[k]['valid']==obs['models'][k]['valid'] and facts[k]['metrics']['hits']==obs['models'][k]['hits'],'self-report differs')
 need(set(p)==expect,'unknown/unverified artifacts');pairs={}
 for seed in (617,122803,671228):
  a,b=rows['old-'+str(seed)],rows['mixed-'+str(seed)];need(set(a)==set(b),'not paired');pairs[str(seed)]=dict(collections.Counter(a[k]+'/'+b[k] for k in a if 'invalid' not in (a[k],b[k])))
 tasks=[dict(id='ORDINARY_FIRE_TRANSFER',diagnosis='Large differences in supervised course actions did not transfer to ordinary Baby matches. Preserve every native loss and distinguish no certified opportunities from certified actions not selected.',acceptance='Verify action-mask keys and real shots per complete valid trajectory across each original spawn. A new candidate must demonstrate active damage, zero self-hits and multiple ordinary native development wins without winning by fallback or timeout.'),dict(id='PERFORMANCE',diagnosis='Keep invalid timed rows as failures of the required ordinary test, not disqualified cases to rerun and erase.',acceptance='Retain first/combat maxima, compare actual compiled vs model runtime with identical observed features and require all registered original games valid at the true limit; local CPU is not server proof.')]
 return dict(schema='katatank-six-standard-native-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),scope='96 known original-start 2P local native cases; invalid retained, zero newly accessed blind cases',facts=dict(arms=facts,paired_valid=pairs,total=96),open=tasks,may_promote=False)
