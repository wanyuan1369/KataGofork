"""Independently account for every raw joint root, legal edge, retained
policy target and actual events of four new registered own-course games."""
import collections,gzip,json,math
from pathlib import Path
from katatank.duel_course_review import H,inside,need,read
from katatank.duel_ray_receipt import numeric
from katatank.duel_bridge_receipt import is_fire
from katatank.duel_forked_training_receipt import totals
SCHEMA='katatank-fresh-same-initializer-four-game-search-v1'
def gzip_data(p):
 with gzip.open(p,'rb') as f:b=f.read(16_000_001)
 need(0<len(b)<=16_000_000,'payload limit');return b
def dist(p,mask):
 need(len(p)==len(mask) and all(math.isfinite(a) and a>=0 and (b or a<1e-12) for a,b in zip(p,mask)) and abs(sum(p)-1)<2e-6,'invalid probability or illegal mass')
def game(fi,reg,j,g,folder):
 x=read(folder/'report.json');p=folder/'verified.npz';n=x['roots'];m=x['rows'];need(m==2*n and n==(x['terminal_tick']+3)//4 and 0<x['terminal_tick']<=x['maxTick']==7200 and x['actual_nn_roots']==n and x['independent_tree_rerun_roots']==[0,n//2,n-1],'partial game/root sampling')
 need(x['map_sha']==j['map_sha'] and x['source']==reg['source'] and x['fingerprint']==reg['model_fingerprint'] and x['checkpoint_sha']==reg['checkpoint_sha'],'foreign weights/map')
 for field,name in [('trace_gzip_sha','trace.json.gz'),('events_sha','events.json.gz'),('td_sha','td.npz'),('learner_sha','learner-view.npz'),('verified_sha','verified.npz'),('initial_bytes_sha','initial-native.bin'),('initial_changes_sha','initial-changes.json')]:need(H((folder/name).read_bytes())==x[field],'changed '+name)
 b=gzip_data(folder/'trace.json.gz');need(H(b)==x['raw_trace_sha'],'changed uncompressed trace');tr=json.loads(b);ev=json.loads(gzip_data(folder/'events.json.gz'));q=j['game'];need(tr['plan']==q and tr['model_fingerprint']==reg['model_fingerprint'] and tr['learner_sha']==x['learner_sha'] and len(tr['root_trace'])==len(ev)==n and q['budget']==4 and q['depth']==1 and q['noise'] is True,'search conditions')
 def vec(k,sh,t,fmt):return numeric(p,k,sh,t,fmt)
 offsets=vec('root_joint_offsets',(n+1,),'<i8','q');sz=offsets[-1];pairs=vec('root_joint_actions',(sz,2),'<i2','h');cnt=vec('root_joint_counts',(sz,),'<i4','i');raw=vec('search_visits',(m,37),'<i4','i');qr=vec('target_int16',(m,37),'<i2','h');target=vec('target_normalized',(m,37),'<f8','d');legal=vec('legal',(m,37),'|b1','?');actual=vec('joint_replay',(n,2),'<i2','h');need(offsets[0]==0 and min(cnt)>0 and all(a<b for a,b in zip(offsets,offsets[1:])),'offsets')
 td=numeric(folder/'td.npz','td',(m,3,3),'<f4','f');need(len(td)==3*m and all(abs(sum(v)-1)<2e-6 and all(math.isfinite(a) and 0<=a<=1.000002 for a in v) for v in td),'not TD distributions')
 fr=fc=multi=change=0;stats=[collections.Counter(),collections.Counter()]
 for i,(trace,e) in enumerate(zip(tr['root_trace'],ev)):
  l,r=offsets[i:i+2];joint=pairs[l:r];weight=cnt[l:r];need(trace['tick']==e['tick']==4*i and trace['root_call']==i and actual[i]==tuple(e['chosen']) and len(set(joint))==len(joint) and sum(weight)==q['budget'],'missing actual branch')
  for s in range(2):
   idx=2*i+s;mask=legal[idx];v=raw[idx];f=e['funnel'][s];z=trace['seats'][s];need(z['chosen']==actual[i][s] and z['seat']==f['seat']==s and mask[z['chosen']] and all(0<=u[s]<37 and mask[u[s]] for u in joint) and len(z['legal'])==37 and tuple(bool(y) for y in z['legal'])==mask,'illegal or mismatched decision')
   hist=collections.Counter()
   for u,w in zip(joint,weight):hist[u[s]]+=w
   need(v==tuple(hist[a] for a in range(37)),'marginal differs from joint');dist(target[idx],mask);dist(z['behavior_prob'],mask);need(max(abs(a-b) for a,b in zip(totals(qr[idx]),target[idx]))<1e-12,'int16 target mismatch')
   vv=sum(y for a,y in enumerate(v) if is_fire(a));fc+=vv;fr+=vv>0;multi+=sum(y>0 for y in v)>1;change+=max(abs(a-b) for a,b in zip(totals(v),target[idx]))>1e-8
   need(bool(f['request'])==is_fire(z['chosen']) and set(f['legal_fire_ids'])=={a for a,h in enumerate(mask) if h and is_fire(a)},'funnel labels')
   stats[s]['eligible']+=bool(f['legal_fire_ids']);stats[s]['requests']+=f['request'];stats[s]['emitted']+=f['emitted']
   if e['tick']==60:need(not f['legal_fire_ids'],'prepared positive starting certificate')
  for h in e['events']:
   owner=h['owner'];victim=h['victim'];need(owner in (0,1) and victim in (0,1) and e['tick']<=h['tick']<=e['tick']+4,'foreign event');stats[owner]['self_hits' if owner==victim else 'hits']+=1
 out=[{k:t[k] for k in ('eligible','requests','emitted','hits','self_hits')} for t in stats]
 need(fc==x['fire_visits'] and fr==x['fire_visit_rows'] and 2*sum(cnt)==x['raw_visits'] and multi==x['multiaction_rows'] and change==x['changed_processed_rows'] and all(all(z[k]==x['firestats'][s][k] for k in z) for s,z in enumerate(out)),'unsafe aggregate')
 return dict(index=x['index'],roots=n,joint_visits=sum(cnt),seat_edges=2*sum(cnt),seat_rows=m,multi=multi,changed=change,fire_rows=fr,fire_visits=fc,fire=out,terminal_tick=x['terminal_tick'],repeated_roots=x['independent_tree_rerun_roots'])
def run(root,manifest,parent):
 root=Path(root).resolve();manifest=Path(manifest);m=read(manifest);need(m['schema']==SCHEMA and m['id']=='FreshSeedOwnSearchFour' and m['parent_receipt_sha256']==parent,'basis');files={}
 for k,a in m['artifacts'].items():
  f=inside(root,a['file']);need(H(f.read_bytes())==a['sha256'],'changed '+k);files[k]=f
 r=read(files['reg']);g=read(files['report']);seed=read(files['fit']);need(r['source']['dirty'] is False and seed['seed']==r['init_seed']==711228 and seed['init_sha']==r['checkpoint_sha']==H(files['checkpoint'].read_bytes()) and seed['before']['raw']==r['model_fingerprint'] and r['samples']==r['swa_count']==0 and g['count']==g['planned']==len(r['plans'])==4 and g['registration_sha']==H(files['reg'].read_bytes()),'not same original initial seed')
 maps={x['map_sha'] for x in r['plans']};need(len(maps)==4 and maps.isdisjoint(read(files['exclusions'])['known_tokens']) and maps.isdisjoint(read(files['held'])['new_maps']),'training geometry overlaps historical or diagnostic games')
 out=[]
 for i,(j,ref) in enumerate(zip(r['plans'],g['facts'])):
  f=files['game'+str(i)];need(ref['index']==j['index']==i and ref['report_sha']==H(f.read_bytes()) and read(f)['registration_sha']==g['registration_sha'] and ref['row_count']==read(f)['rows'],'missing precommitted game');out.append(game(i,r,j,g,f.parent))
 need(sum(x['joint_visits'] for x in out)*2==g['total_visits'] and sum(x['roots'] for x in out)==g['total_roots'] and sum(x['seat_rows'] for x in out)==g['total_rows'],'double-counted joint visits')
 return dict(schema='katatank-fresh-search-data-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(manifest.read_bytes()),facts=dict(initial=r['checkpoint_sha'],games=out),scope='Four generated training geometries, first/middle/last tree re-searched per game; complete public inputs/replay and joined marginals, target arithmetic, terminal result and fire accounting. Not a standard-start Baby matchup or a full per-root tree re-search.',may_promote=False,open=[dict(id='FRESH_SEARCH_TO_OWN_AGENT',diagnosis='New original initialization produced both attack sequences and failures in genuine own-game search. Only 26 of 3188 seat rows have a fire visit, and none started with an immediate certificate. Selfplay search strength does not deploy itself.',acceptance='Use every registered search game and retain losing/no-window rows. Restore same initial checkpoint, optimize policy/value/TD, freeze candidate and independent maps before evaluation, and compare actual movement and pre-damage offense on both seats against a responsive opponent.')])
