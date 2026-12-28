"""Describe search-label coverage from real private shards; no strength extrapolation."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
def summary(folder):
    folder=Path(folder);rep=json.loads((folder/'report.json').read_text()); rows=0;count=collections.Counter();values=collections.Counter();entropy=0.;times=[];joint_checked=0
    for g in rep['matches']:
        names=[p for p in folder.glob('*-*.npz') if hashlib.sha256(p.read_bytes()).hexdigest()==g['shard_sha256']]
        if len(names)!=1:raise ValueError('shard hashes')
        with np.load(names[0],allow_pickle=False) as z:
            a=z['search_visits'];leg=z['legal'];v=z['row_terminal_points']
            if a.shape!=leg.shape or (a<0).any() or (a[~leg]!=0).any() or not np.all(a.sum(1)==rep['visits_per_root']):raise ValueError('bad visits')
            p=a/rep['visits_per_root'];rows+=len(a);count.update((a>0).sum(1).tolist());values.update(map(float,v));entropy-=float((p[p>0]*np.log2(p[p>0])).sum())
            if 'root_joint_offsets' in z:
                off,actions,jcount=z['root_joint_offsets'],z['root_joint_actions'],z['root_joint_counts']
                if len(off)!=len(a)+1 or off[0]!=0 or off[-1]!=len(actions) or len(actions)!=len(jcount) or not np.all(np.diff(off)>0) or not np.all(jcount>0):raise ValueError('bad joint shape')
                for i,row in enumerate(a):
                    x=actions[off[i]:off[i+1],g['seat']];n=jcount[off[i]:off[i+1]];r=np.zeros_like(row);np.add.at(r,x,n)
                    if not np.array_equal(row,r):raise ValueError('joint projection')
                    joint_checked+=1
        if 'reanalysis_seconds' in g:times.append(g['reanalysis_seconds'])
    return dict(rows=rows,positive_actions_histogram=dict(sorted(count.items())),multi_action_rows=rows-count[1],mean_visit_entropy_bits=entropy/rows,terminal_points_histogram=dict(values),root_joint_verified_rows=joint_checked,recorded_reanalysis_wall_seconds=sum(times) if len(times)==len(rep['matches']) else None,scope='frozen training labels only; entropy is not a strength metric')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');print(json.dumps(summary(p.parse_args().run),indent=2))
