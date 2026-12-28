"""Read-only existing own training roots; no model, search or user games.
Temperature samples are explicitly counterfactual, never rewrite tape actions.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from katatank.behavior_temperature import sample_behavior,provenance_record,go_temperature
from katatank.behavior_temperature_oracle import OIDS,checked
from katatank.nn_features import action_id,ACTIONS
def h(b):return hashlib.sha256(b).hexdigest()
def objsha(a):
    a=np.ascontiguousarray(a);return h(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes())
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 root=Path(a.root);out=Path(a.out);out.mkdir(exist_ok=False)
 specs=[(0,0),(3,0),(5,1)];samples=[];fire=np.array([bool(x.get('fire')) for x in ACTIONS])
 for i,seat in specs:
    part=i%2;d=root/f'dynamic-fit-data-{part}';meta=json.loads((d/'report.json').read_bytes());f=next(q for q in meta['facts'] if q['index']==i and q['seat']==seat)
    npz=d/f'{i}-{seat}.npz';raw=npz.read_bytes()
    if h(raw)!=f['npz_sha']:raise ValueError('source shard hash')
    teacher=root/f'dynamic-course-train-{part}';tape=teacher/f'{i}-{seat}.json';b=tape.read_bytes()
    if h(b)!=f['source_sha']:raise ValueError('source tape hash')
    original=dict(json.loads(b))
    with np.load(npz,allow_pickle=False) as z:
        counts=z['search_visits'];mask=z['legal'];q=z['root_q_wl'];ticks=z['tick'];prep=z['prep'];acts=z['own_actual_action'];joint_offsets=z['root_joint_offsets'];joint_counts=z['root_joint_counts'];joint_actions=z['root_joint_actions']
        ids=[0,int(np.flatnonzero(~prep)[0])];fire_rows=np.flatnonzero((~prep)&mask[:,fire].any(1))
        if len(fire_rows):ids.append(int(fire_rows[0]))
        for k in sorted(set(ids)):
            tick=int(ticks[k]);actual=action_id(original[tick][seat],tick<60)
            if actual!=int(acts[k]):raise ValueError('actual tape action drift')
            r=counts[k].copy();l=mask[k].copy();target=r.copy();rootq=q[k].copy()
            prev=[objsha(x) for x in (r,l,target,rootq)]
            lo,hi=int(joint_offsets[k]),int(joint_offsets[k+1]);rebuilt=np.zeros_like(r)
            for pair,n in zip(joint_actions[lo:hi],joint_counts[lo:hi]):rebuilt[pair[seat]]+=n
            if not np.array_equal(rebuilt,r) or np.any(r[~l]):raise ValueError('raw own marginals')
            variants=[]
            for T,B,u in ((0.,1.,.125),(.15,1.,.375),(.75,1.,.375),(1.,1.,.625),(.0,.1,.875)):
                p1,s=sample_behavior(r,l,temperature=T,only_below_prob=B,known_random_variate=u,candidate_mask=l)
                if any(p for p,legal in zip(s.normalized_probabilities,l) if not legal):raise ValueError('invalid sampling mass')
                if s.chosen_index is not None and not l[s.chosen_index]:raise ValueError('invalid sample')
                rec=provenance_record(prepared=p1,sample=s,behavior_action=actual,policy_target=target,root_q=rootq,
                    sampling_weight_source='actual own raw marginal visits only; not reconstructed Go final LCB-disabled playSelectionValues',
                    behavior_source='actual own teacher tape, not sampled by this offline module. No known historical uniform variate; each supplied u is a separate diagnostic fixture.')
                # Convert scalar array elements from NumPy to JSON without
                # changing raw values or interpretation.
                rec['policy_target']=[int(v) for v in rec['policy_target']]
                rec['root_q']=[float(v) for v in rec['root_q']]
                variants.append(rec)
            if [objsha(x) for x in (r,l,target,rootq)]!=prev:raise RuntimeError('mutable target/Q/mask')
            samples.append(dict(index=i,seat=seat,tick=tick,source_shard_sha=h(raw),source_tape_sha=h(b),stored_behavior_action=actual,stored_action_vector=original[tick][seat],root_marginal_hash=prev[0],legality_hash=prev[1],policy_target_hash=prev[2],root_q_hash=prev[3],actual_raw_joint_visits=int(np.sum(joint_counts[lo:hi])),variants=variants))
    if h(npz.read_bytes())!=h(raw) or h(tape.read_bytes())!=h(b):raise RuntimeError('input mutation')
 for source in OIDS:checked(source)
 report=dict(scope='existing own training roots only; no search, learning, opponent, map execution or target change',pinned_source_git_blob_oids=OIDS,original_selfplay1_cfg=dict(early=.75,late=.15,halflife_go_turns=19,temperature_only_below_prob_default=1.,root_prior_temperature_early=1.25,root_prior_temperature=1.1,root_noise_enabled=True,root_dirichlet_noise_total_concentration=10.83,root_dirichlet_noise_weight=.25,root_symmetries=4,chosen_move_subtract=0,chosen_move_prune=1),go_schedule_examples=[dict(turn=t,area='19x19',temp=go_temperature(halflife=19,early=.75,late=.15,current_turn=t,board_x=19,board_y=19)) for t in (0,19,38,76)],tank_mapping='none declared; all fixture temperatures supplied explicitly',selected_roots=samples)
 (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(dict(roots=len(samples),temperatures_per_root=5,variants=len(samples)*5,changed_real_behavior=0,target_or_q_mutations=0)))
if __name__=='__main__':main()
