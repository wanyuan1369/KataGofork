import argparse,time,statistics,json
from pathlib import Path
import numpy as np
from katatank.duel_r99_motion_features_probe import cases
from katatank.duel_wall_motion_features import insert
from katatank.nn_features import encode_public,encode_subcell_v2_reference,FEATURE_SCHEMA
from katatank.duel_provenance import identity
from katatank.duel_frontload_course import native
from katatank.duel_r99_wall_alias import flat_hash,same
from katatank.checkpoint import load_checkpoint
from katatank.duel_r71_isolated_lineage import dump
from katatank.duel_r70_fire_coverage import sha
from katatank.course92_row_commitment import REGISTRY_SHA
def main(out,w):
    out.mkdir(exist_ok=False);assert FEATURE_SCHEMA=='katatank-public-wall-motion-v1' and not identity()['dirty'];rows=[];dur=[];first=[];old_times=[];new_times=[]
    for item in cases(99009881):
        a=item['a']
        for s in (0,1):
            o,c=a.observation(s);t=time.perf_counter_ns();old=encode_subcell_v2_reference(o,c);old_times.append((time.perf_counter_ns()-t)/1e6)
            t=time.perf_counter_ns();actual=encode_public(o,c);new_times.append((time.perf_counter_ns()-t)/1e6)
            b=a.clone();q=b.match.S.tanks[s];q.cooldown=int(q.cooldown)+1;q.kills=int(q.kills)+1;oo,cc=b.observation(s)
            assert o==oo and c==cc and native(a)!=native(b)
            sameen=encode_public(oo,cc);assert same(actual,sameen)
            vals=[]
            for _ in range(4):
                t=time.perf_counter_ns();en=insert(o,old[0],old[3]);v=(time.perf_counter_ns()-t)/1e6
                assert np.array_equal(en,actual[0]);vals.append(v);dur.append(v)
            first.append(vals[0]);rows.append(dict(kind=item['kind'],parameter=item['parameter'],seat=s,state=native(a),hidden_twin=native(b),same_feature=flat_hash(actual),increment_ms=vals))
    p=w/'r92-mix-fit/candidate.ckpt';assert sha(p)=='197666fab3925d1b9971dc37cb4238dee5a09e5a92cf41e04ae45fa410bfb7b7'
    try:load_checkpoint(p,expected_config='b4c32',expected_batch=8,expected_optimizer='SGD',expected_no_lr_warmup=False,expected_registered_registry=REGISTRY_SHA,expected_file_sha256=sha(p))
    except ValueError as e:negative=str(e)
    else:raise RuntimeError('old feature model admitted')
    dump(out/'report.json',dict(source=identity(),rows=len(rows),hidden_twin_equal=len(rows),feature_schema=FEATURE_SCHEMA,old_weight_sha=sha(p),old_weight_rejected=negative,insert_only_samples=len(dur),insert_median_ms=statistics.median(dur),insert_peak_ms=max(dur),insert_first_peak_ms=max(first),old_encoder_sample_peak_ms=max(old_times),new_encoder_sample_peak_ms=max(new_times),scope='Measured single local process public feature addition only (not official budget or inference). Synthetic hidden cooldown/kills twin exact; old true registered weights rejected. No policy training or opponent execution.'))
    dump(out/'hidden-twins.json',rows)
    print('R99_BOUNDARY',len(rows),negative,statistics.median(dur),max(dur),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();main(a.out,a.workspace)
