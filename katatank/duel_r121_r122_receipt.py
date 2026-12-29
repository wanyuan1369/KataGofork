"""Actual repeated-root deduplication and current policy action-collapse facts."""
import collections,gzip,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r121-r122-action-gap-v1'
def run(root,manifest,parent):
    root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R121R122NoEarlyActionChange' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
    r=read(f['grid_reg']);i=read(f['grid_ind']);fix=read(f['grid_fixture'])
    need(r['old_holdouts_sha']==h('fit_maps') and r['source']==i['source'] and not r['source']['dirty'] and h('grid_fixture')==r['fixture_sha'] and len(r['roots'])==len(i['facts'])==24 and len(fix['fractional_positive_pairs'])==24 and fix['checks']==864 and fix['wall_negative']==45 and fix['far_negative']==45,'actual finite grid registration')
    d=f['grid_reg'].parent;unique={};allkeys=set();checked=0
    for q,x in zip(r['roots'],i['facts']):
        j=q['index'];p=d/f'{j}.json.gz';z=json.loads(gzip.decompress(p.read_bytes()));key=(q['root_sha'],q['seat'])
        need(j==x['index'] and key==(x['root_sha'],x['seat']) and z['root_sha']==key[0] and H(p.read_bytes())==x['source_sha'] and len(z['branches'])==x['motions']==45,'actual physical motion root')
        k=(q['arm'],q['row']['index'],q['seat']);need(k not in allkeys,'duplicated registered arm/map/seat');allkeys.add(k)
        data=dict(branches=z['branches'],stats=z['stats'],direct=z['rootdirect'])
        if key in unique:need(unique[key]==data,'same physical root differs')
        else:unique[key]=data
        checked+=x['actual_shot_trajectory_decisions']
    need(len(unique)==i['distinct_native_seat_roots']==8 and checked==279 and len(allkeys)==24,'actual eight roots not 24')
    ag=collections.defaultdict(collections.Counter);positive=collections.Counter()
    for x in unique.values():
        need(x['direct']==[],'no already certified root fire')
        for g,z in x['stats'].items():
            positive[g]+=z['child_certified_window_branches']>0;ag[g].update(z)
            need(z['child_exclusive_vs_original_rival']==z['strict_prior_hit_paths']==z['selfhit_paths']==z['root_legal_fire']==0 and z['emitted_paths']==z['hit_paths']==z['child_fire_candidates'],'only simultaneous injury possibilities')
    need([ag[k]['root_motion_candidates'] for k in ('original','turn-quarter','move-half-turn-quarter')]==[120,216,360] and [ag[k]['child_certified_window_branches'] for k in ('original','turn-quarter','move-half-turn-quarter')]==[4,8,15] and [ag[k]['child_fire_candidates'] for k in ('original','turn-quarter','move-half-turn-quarter')]==[11,38,93] and set(positive.values())=={1},'verified one positive physical root only')
    x=read(f['diag']);need(x['R119_registration_sha']==h('fit_reg') and not x['source']['dirty'] and x['observations_sha']==h('diag_rows') and len(x['matches'])==24,'actual current trained policies')
    by={(z['arm'],z['map'],z['seat']):z for z in x['matches']};stats=collections.Counter();pub=collections.defaultdict(dict)
    for line in f['diag_rows'].read_text().splitlines():
        z=json.loads(line);k=(z['arm'],z['map'],z['seat']);a=by[k];p=root/'r119-fit/eval'/z['arm']/f"{z['map']}-{z['seat']}-funnel.json"
        # Cross-link to independently replayed final match/funnel bytes.
        need(a['funnel_sha']==H(p.read_bytes()),'current final game funnel')
        legal=z['legal'];chosen=[]
        for model,b in z['models'].items():
            l=b['legal_logits'];need(len(l)==len(legal)==37 and all((v is not None)==bool(k1) for v,k1 in zip(l,legal)) and all(math.isfinite(v) for v in l if v is not None),'actual legal logits')
            pick=max((j for j,v in enumerate(legal) if v),key=lambda j:l[j]);need(b['action']==pick,'legal argmax');chosen.append(pick)
        need(len(chosen)==3 and len(set(chosen))==1 and chosen[0]==z['actual_action'],'all model same actual action')
        phase='prep' if z['prep'] else 'battle';stats[phase]+=1
        if phase=='battle':
            need(chosen[0]==33,'current battle action collapse')
            stats['strict']+=z['tick']<a['first_damage'];stats['injury']+=z['tick']==a['first_damage']
        key=(z['map'],z['seat'],z['tick'],z['public_sha']);pub[key][z['arm']]=z['actual_action']
    same=[k for k,v in pub.items() if set(v)=={'initial','pvt','paired'}]
    need(stats=={'prep':360,'battle':168,'strict':144,'injury':24} and len(same)==x['true_same_public_all3']==176 and all(len(set(pub[k].values()))==1 for k in same),'actual full matched public/root count')
    # Recalculate reported local shared-stem gradient-combination cosines from
    # independently preserved Gram matrices, not claim a new backward pass.
    neg={}
    for arm,rows in x['gradient'].items():
        need(len(rows)==6,'six registered sample batches')
        count=0
        for q in rows:
            dot=q['dot'];need(len(dot)==6 and all(len(a)==6 for a in dot),'six objective gradient gram')
            cross=sum(dot[j][k] for j in range(3) for k in range(3,6));u=sum(dot[j][k] for j in range(3) for k in range(3));v=sum(dot[j][k] for j in range(3,6) for k in range(3,6));cos=cross/math.sqrt(u*v)
            need(abs(cross-q['PVT_aux_inner'])<1e-8 and abs(cos-q['PVT_aux_cosine'])<1e-8,'actual recorded gradient algebra')
            count+=cos<0
        neg[arm]=count
    need(neg=={'initial':3,'pvt':5,'paired':5} and [x['per_model'][a]['strict_before_injury']['rank'] for a in ('initial','pvt','paired')]==[5,5,4],'current rank and local gradient differences')
    return dict(schema='katatank-r121-r122-action-gap-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(grid_registered=24,distinct_physical_roots=8,grid={k:dict(v) for k,v in ag.items()},fixture_checks=864,actual_grid_paths=279,rank_strict_preinjury=[5,5,4],recorded_argmax_same=528,battle_action33=168,strict_preinjury=144,matched_public_all3=176,gradient_negative_local_combination=neg,originality=dict(baby_role='not present',baby_action_labels=False)),scope='Actual current network diagnostic on all 24 development tapes and finite original-C fractional-action probe. 24 arm keys only 8 distinct physical roots; every added certified shot was same mutual-injury window. No continuous impossibility, action-head promotion, new competitive game or causal objective claim.',may_promote=False,open=[
        dict(id='ACTION_RESOLUTION_PREINJURY',diagnosis='R121 finer motion grid adds candidates only in one of eight distinct prior-injury physical roots, no exclusive window or earlier hit. No reason yet to enlarge action head.',acceptance='Do not elevate action-resolution complexity without multiple new independent actual asymmetric window/active-win witnesses. Keep strict V3 safety.'),
        dict(id='PREINJURY_POLICY_ARGMAX',diagnosis='R122 all 528 legal argmax unchanged despite real logits changed, all168 battle rows choose action33 incl144 strictly preinjury. Current readout ranks5/5/4, not old single-ray limit. Local gradient conflicts on3/6,5/6,5/6 samples not causal proof.',acceptance='New independent diverse response and both-side true search courses with distinct preinjury non33 valid alternatives and actual active hit. Compare original warmup or original early-temperature option singly, record movement target and argmax margins; require actual timed public-agent wins.')
    ])
