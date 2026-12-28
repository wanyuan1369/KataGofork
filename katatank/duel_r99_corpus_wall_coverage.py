"""Read-only conversion diagnostic on the exact 857 original own teacher rows.
No model training, no external opponent actions, no heldout content."""
import argparse,collections,gzip,json,math,tempfile
from pathlib import Path
import numpy as np
from katatank.duel_r92_mix_admission import check,H,sha
from katatank.duel_r90_failed_root_course import root_for
from katatank.duel_frontload_course import initial,native,rival
from katatank.duel_event_oracle import Oracle
from katatank.nn_features import encode_public,encode_subcell_v2_reference,FEATURE_SCHEMA,ACTIONS
from katatank.duel_wall_motion_features import pose4,MOVES,closest,walls_from
from katatank.duel_r99_wall_alias import flat_hash
from katatank.duel_r71_isolated_lineage import dump
from katatank.duel_provenance import identity
from katatank.course92_row_commitment import REGISTRY_SHA
def free_pose(o,m,t):
    q=o['self'];x,y,a,v,s=(float(q[k]) for k in ('x','y','angle','moveSpeed','turnSpeed'))
    for _ in range(4):
        a+=t*s*(1./60.)
        x+=math.cos(a)*m*v*(1./60.);y+=math.sin(a)*m*v*(1./60.)
    return x,y,a
def main(w,out):
    out.mkdir(exist_ok=False);assert FEATURE_SCHEMA=='katatank-public-wall-motion-v1' and not identity()['dirty']
    reg,entries,chunks=check(w);assert H(json.dumps(reg,sort_keys=True,separators=(',',':'),allow_nan=False).encode())==REGISTRY_SHA
    mapreg={a:json.loads((w/a/'registration.json').read_bytes()) for a in ('r79-course','r90-root-course')}
    games=[];rows=[];by=collections.defaultdict(collections.Counter);new_arrays=[]
    with tempfile.TemporaryDirectory() as tmp:
      ora=Oracle(Path(tmp))
      for e,(x,td,pts) in zip(entries,chunks):
        arc=e['archive'];r=mapreg[arc]['maps'][e['index']];s=e['seat'];p=w/arc/f"full-{e['index']}-{s}-guide";rep=json.loads((p/'report.json').read_bytes());tr=json.loads(gzip.decompress((p/'trace.json.gz').read_bytes()))
        if arc=='r90-root-course':a=root_for(w,w/arc,r,s,ora)
        else:
          a=initial(r)
          for _ in range(15):a.advance([{},{}])
          assert native(a)==r['initial_sha']
        assert len(tr['actual'])==len(x['tick'])==e['rows'];ns=[];count=by[arc]
        for j,(q,z) in enumerate(zip(tr['actual'],tr['search'])):
          assert a.tick==q['tick']==x['tick'][j] and native(a)==z['root_sha']
          o,c=a.observation(s);old=encode_subcell_v2_reference(o,c);new=encode_public(o,c)
          for k,v in zip(('spatial','global_input','legal','cell','prep'),old):assert np.array_equal(v,x[k][j])
          assert np.array_equal(old[0][:16],new[0][:16]) and all(np.array_equal(old[k],new[k]) for k in range(1,5))
          wall_ids=[];errors=[];pose=[]
          for m,t in MOVES:
            predicted=pose4(o,m,t);free=free_pose(o,m,t);err=math.dist(predicted[:2],free[:2]);pose.append(predicted);errors.append(err)
            if err>1e-7:wall_ids.extend(i for i in range(7,37) if ACTIONS[i]['move']==m and ACTIONS[i]['turn']==t)
          chosen=int(x['chosen'][j]);votes=int(x['search_visits'][j,wall_ids].sum());mass=float(x['target_normalized'][j,wall_ids].sum())
          me=o['self'];distance=closest(me['x'],me['y'],walls_from(o))[0]
          actual=q['actual_joint'];assert actual[s]==ACTIONS[chosen] and actual[1-s]==rival(*a.observation(1-s))
          ev=ora.step(a,actual);assert ev==q['events'] and native(a)==q['after_state_sha']
          fact=dict(archive=arc,map=e['map'],seat=s,tick=int(x['tick'][j]),old_input=flat_hash(old),new_input=flat_hash(new),root=z['root_sha'],wall_ids=wall_ids,wall_error=errors,clearance=float(distance-16.),chosen=chosen,chosen_wall_impeded=chosen in wall_ids,wall_visit_count=votes,wall_policy_mass=mass)
          rows.append(fact);ns.append(new[0]);count['rows']+=1;count['some_move_wall_rows']+=bool(wall_ids);count['chosen_wall_rows']+=chosen in wall_ids;count['wall_visit_rows']+=votes>0;count['wall_policy_rows']+=mass>0;count['wall_visits_total']+=votes;count['wall_policy_mass_total']+=mass
        assert a.terminal and native(a)==rep['end_sha'];points,_=a.scores();assert np.array_equal(pts,[points[i] for i in (0,1)])
        games.append(dict(archive=arc,map=e['map'],seat=s,source_label_sha=e['labels_sha'],rows=e['rows'],terminal_sha=native(a),new_spatial_sha=H(np.stack(ns).tobytes())))
        new_arrays.append(np.stack(ns));print('R99_COVER',arc,e['index'],s,e['rows'],flush=True)
    assert len(rows)==857 and len(games)==40
    # Save exact converted spatial arrays only; nonspatial labels are unchanged
    # and remain in the registered original corpus, not relabeled search.
    np.savez_compressed(out/'new-spatial-only.npz',**{f'game-{i}':a for i,a in enumerate(new_arrays)})
    dump(out/'rows.json',rows);dump(out/'report.json',dict(source=identity(),registry_sha=REGISTRY_SHA,games=games,counts={k:dict(v) for k,v in by.items()},new_spatial_sha=sha(out/'new-spatial-only.npz'),rows_sha=sha(out/'rows.json'),scope='All 857 actual original own R79/R90 rows replayed and old features/actual actions/events/terminals verified, exact new observation only, zero labels changed. Wall-only counterfactual coverage, not opponent-aware safety or learning. No weights updated, no old sealed evaluation opened.'))
    print('R99_COVERAGE',dict(by),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();main(a.workspace,a.out)
