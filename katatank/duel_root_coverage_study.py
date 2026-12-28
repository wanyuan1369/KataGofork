"""Same actual local game roots and frozen network, paired 8/32 raw search.
Diagnostic counts only, no game actor, no training, no opponent code.
"""
import argparse,collections,hashlib,json,math,tempfile
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_train import load_maps
from katatank.native_arena import NativeArena
from katatank.duel_provenance import identity
from katatank.nn_features import encode_public,ACTIONS,FEATURE_SCHEMA
from katatank.checkpoint import load_checkpoint
from katatank.simultaneous_search import SimultaneousSearch,NetworkEvaluator
from katatank.synchronous_training import GraphTable,build_graph,build_node_stats,build_puct,build_fpu,build_selection,build_recompute
from katatank.wave_search import WaveSearch
from katatank.root_coverage_profile import BASELINE,EXPERIMENT
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS])
def sha(b):return hashlib.sha256(b).hexdigest()
def native_sha(ar):
    b,c=ar.native_state_bytes();return sha(b+bytes(c))
def feature_hash(ar):
    out=b''
    for i in range(ar.n):
        enc=encode_public(*ar.observation(i))
        for x in enc:out+=np.asarray(x).tobytes()
    return sha(out)
def source_courses(path):
    root=Path(path);j=json.loads((root/'report.json').read_bytes())
    selected=[x for x in j['facts'] if x['index']<4 and int(x['name'].split('-')[1]) in (0,4)]
    if len(selected)!=8:raise ValueError('fixed map/bucket manifest mismatch')
    return root,selected
def replay(maps,root,f,choose=None,ticks=None):
    i=f['index'];geo,r=maps[i]
    if i>=4 or geo!=f['map']:raise ValueError('source split')
    ar=NativeArena(r['map'],f['spawns'],['scout','heavy'],seed=f['seed']);p=root/f"{f['name']}-lookahead.json";raw=p.read_bytes();ref=f['arms']['lookahead']
    if sha(raw)!=ref['tape_sha'] or ref['first_request'] is None:raise ValueError('source tape')
    found={}
    for tick,acts in json.loads(raw):
        if tick!=ar.tick:raise ValueError('tick')
        if choose and 60<=tick<=ref['first_request']:
            legal=encode_public(*ar.observation(0))[2];tag='legal_fire_window' if legal[FIRE].any() else 'no_fire_window'
            if tag not in found:found[tag]=(tick,ar.clone())
        elif ticks is not None and tick in ticks:found[tick]=ar.clone()
        ar.advance(acts)
    if not ar.terminal or native_sha(ar)!=ref['terminal_sha']:raise ValueError('actual full tape terminal mismatch')
    return found
def prereg(a):
    maps=load_maps(a.maps);root,cs=source_courses(a.courses);entries=[];missing=[]
    for f in cs:
        found=replay(maps,root,f,choose=True)
        for tag in ('legal_fire_window','no_fire_window'):
            if tag not in found:missing.append(dict(course=f['name'],stratum=tag));continue
            tick,ar=found[tag]
            legal=[encode_public(*ar.observation(i))[2].astype(int).tolist() for i in range(2)]
            entries.append(dict(course=f['name'],map=f['map'],index=f['index'],tick=tick,stratum=tag,native_state_sha=native_sha(ar),public_features_sha=feature_hash(ar),legal=legal,first_request=f['arms']['lookahead']['first_request'],tape_sha=f['arms']['lookahead']['tape_sha']))
    doc=dict(source=identity(),feature_schema=FEATURE_SCHEMA,model_sha=sha(Path(a.checkpoint).read_bytes()),map_file_sha=sha(Path(a.maps).read_bytes()),course_report_sha=sha((root/'report.json').read_bytes()),selection='training indices0..3 only, buckets0 and4 independently chosen before results; earliest battle root in each observed legal/no-fire class at or before first own request; missing retained',paths=['sequential','wave2'],budgets=[8,32],profiles=[BASELINE,EXPERIMENT],search_depth_decisions=2,entries=entries,missing=missing,scope='actual raw search distribution, not training policy targets or competition outcomes')
    with open(a.out,'x') as p:json.dump(doc,p,indent=2)
    print(len(entries),missing,flush=True)
def stats(counts,legal):
    v=counts[counts>0];p=v/counts.sum()
    return dict(legal_actions=int(legal.sum()),legal_fire_actions=int(legal[FIRE].sum()),unique_visited=int(len(v)),non_single=bool(len(v)>1),entropy_bits=float(-np.sum(p*np.log2(p))),fire_visits=int(counts[FIRE].sum()),any_fire_visit=bool(counts[FIRE].sum()),total=int(counts.sum()))
def run(a):
    maps=load_maps(a.maps);root,cs=source_courses(a.courses);reg=json.load(open(a.registration));source=identity()
    if reg['source']!=source or reg['feature_schema']!=FEATURE_SCHEMA or reg['model_sha']!=sha(Path(a.checkpoint).read_bytes()) or reg['map_file_sha']!=sha(Path(a.maps).read_bytes()) or reg['course_report_sha']!=sha((root/'report.json').read_bytes()):raise ValueError('prereg/source mismatch')
    torch.set_num_threads(1);e=NetworkEvaluator(load_checkpoint(a.checkpoint).model.eval());out=Path(a.out);out.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);graph=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        with (out/'roots.jsonl').open('x',buffering=1) as fp:
            for f in cs:
                es=[z for z in reg['entries'] if z['course']==f['name']];states=replay(maps,root,f,ticks={z['tick'] for z in es})
                for z in es:
                    ar=states[z['tick']];legal=np.asarray(z['legal'],dtype=bool)
                    if native_sha(ar)!=z['native_state_sha'] or feature_hash(ar)!=z['public_features_sha']:raise ValueError('actual root mismatch')
                    for budget in reg['budgets']:
                        for prof in reg['profiles']:
                            with GraphTable(graph) as table:
                                args=(table,*libs,e,e.fingerprint.encode(),reg['search_depth_decisions'])
                                obj=SimultaneousSearch(*args,root_coverage_profile=prof) if a.path=='sequential' else WaveSearch(*args,leaf_batch=2,root_coverage_profile=prof)
                                with obj as search:
                                    v=search.run(ar,budget);joint=sorted(search.root_joint_visits.items());prior=search.root.priors.copy();forced=search.root_forced_events.copy()
                            rebuild=np.zeros_like(v)
                            for pair,n in joint:
                                for i,k in enumerate(pair):rebuild[i,k]+=n
                            if not np.array_equal(v,rebuild) or np.any(v<0) or np.any(v[~legal]) or any(v.sum(1)!=budget) or sum(n for _,n in joint)!=budget:raise ValueError('marginal/joint accounting')
                            if native_sha(ar)!=z['native_state_sha']:raise ValueError('mutated root')
                            rec=dict(root=z,path=a.path,budget=budget,profile=prof,actual_raw_diagnostic_counts=v.tolist(),joint=[[list(map(int,pair)),int(n)] for pair,n in joint],network_prior=prior.tolist(),forced_events=forced,stats=[stats(v[i],legal[i]) for i in range(2)])
                            fp.write(json.dumps(rec,separators=(',',':'))+'\n')
    (out/'report.json').write_text(json.dumps(dict(source=source,model_fingerprint=e.fingerprint,prereg_sha=sha(Path(a.registration).read_bytes()),rows_sha=sha((out/'roots.jsonl').read_bytes()),scope='diagnostic-only, no training targets',path=a.path),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=('preregister','run'),required=True)
 for k in ('maps','courses','checkpoint','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--path',choices=('sequential','wave2'));p.add_argument('--registration');a=p.parse_args()
 if a.mode=='preregister':prereg(a)
 else:run(a)
