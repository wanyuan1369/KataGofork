"""Compare a frozen child with its actual parent on an unchanged 2P development roster."""
from pathlib import Path
import collections,hashlib,json,sys
from katatank.duel_development_roster import require,SCOPE
def digest(b):return hashlib.sha256(b).hexdigest()
def compare(root):
 root=Path(root);reg=json.loads((root/'registration.json').read_bytes());by={};arms={};details={}
 for arm,h in reg['weights'].items():
  log=root/(arm+'.jsonl');rows=[json.loads(s) for s in log.read_bytes().splitlines()];v=json.loads((root/(arm+'-verdict.json')).read_bytes());assert v['source_eval_sha256']==digest(log.read_bytes())
  vals={};tt=collections.Counter();failures=[];valid=[]
  for z in rows:
   g,seat=z['map_sha256'],z['seat'];key=(g,z['setup_sha256'],z['seed'],seat)
   assert key not in vals and z['source']==reg['source'] and z['source']['dirty'] is False and z['model_sha256']==h and z['profile_ablation'] is False and g not in z['trained_geometry']
   assert z['opponent']['native'] is True and z['opponent']['clock'] is True and [z['opponent']['file'],z['opponent']['library']]==reg['opponent']
   vals[key]=z['outcome'];tt[z['outcome']]+=1
   if z['outcome']=='invalid':
    failures.append(dict(map=g,hero_seat=seat,**z['invalid']));continue
   t=(root/(arm+'.jsonl.tapes')/(g+'-'+str(seat)+'.json')).read_bytes()
   assert digest(t)==z['tape_file_sha256'] and z['native_fallback_frames']==0 and not z['invalid'] and max(z['peak_ms'])<=100
   records=json.loads(t);assert [x[0] for x in records]==list(range(0,z['tick'],4)) and len(records)==z['calls'][0]==z['calls'][1]
   trace=hashlib.sha256()
   for _,acts in records:trace.update(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n')
   assert trace.hexdigest()==z['trace_sha256'];valid.append(z)
  r=require(SCOPE,vals.keys());assert r['registered_original_starts'] and len(vals)==len(reg['keys'])==16
  assert set((g,setup,seed,seat) for g,seat,seed,setup in reg['keys'])==set(vals) and v['valid']==len(valid) and v['games']==len(vals) and dict(tt-collections.Counter(invalid=tt['invalid']))==v['WDL']
  by[arm]=vals;arms[arm]={k:tt[k] for k in ('win','draw','loss','invalid')};details[arm]=dict(valid=len(valid),peak_valid_ms=max(max(x['peak_ms']) for x in valid) if valid else None,all_invalid=failures,own_timeouts=sum(i.get('seat')==i['hero_seat'] for i in failures),other_timeouts=sum(i.get('seat')!=i['hero_seat'] for i in failures),native_fallback_frames_valid=0,guard_evidence={k:v[k] for k in ('own_shots','hits_on_opponent','self_hits','selfshot_deaths','eligible_decisions','safety_gate')},candidate_sha256=h)
 a,b=by['parent'],by['offspring'];assert set(a)==set(b);pairs=[(a[k],b[k]) for k in a if 'invalid' not in (a[k],b[k])];return dict(scope='Previously reserved ordinary original starts, known development only. No official/blind/5000 and no assertion of zero chance outside these starts.',roster=r,registration_sha=digest((root/'registration.json').read_bytes()),source=reg['source'],arms_compact=arms,arms=details,shared_valid=len(pairs),paired_outcomes=dict(collections.Counter('/'.join(p) for p in pairs)),promote=False)
if __name__=='__main__':
 print(json.dumps(compare(sys.argv[1]),indent=2))
