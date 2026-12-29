"""Recovered artifacts: finite/offline results, never a candidate approval.

Each enrolled manifest binds actual archive members, not remembered results.
Separate independent checks are described as reviewer checks, not new games.
"""
import collections,itertools
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files

SCHEMA='katatank-r114-storage-recovery-v1'
PINS={'official':'16c74994afef323d2de715f671547410fe948504','fork':'7c2d949c89872bcb040e8ee1189cd3193ee4a3bb','port':'f904208a702f3d62e0f3e1b047475a7206a71085'}
DRIFT={'python/katago/train/data_processing_pytorch.py':'M','python/shuffle.py':'M','python/train.py':'M'}
def links(d,r):
    for fn,key in (('trace.json.gz','trace_sha'),('actual-search.npz','labels_sha')):
        need(H((d/fn).read_bytes())==r[key],f'changed course {d.name}/{fn}')
    need(r['terminal'] and r['stop']=='terminal' and r['td_rows']==r['roots']>0 and 0<=r['over100']<=r['roots'],'not complete terminal evidence')
def course(base,keys):
    out={}
    need({p.parent.name for p in base.glob('*/report.json')}==set(keys),'course coverage')
    for k in keys:
        d=base/k;r=read(d/'report.json');links(d,r);out[k]=r
    return out
def aggregate(rows):
    out=collections.defaultdict(collections.Counter)
    for k,r in rows.items():
        seat=int(k.split('-')[1]);a,b=r['points'][seat],r['points'][1-seat];z=out[r['mode']]
        z['win' if a>b else 'draw' if a==b else 'loss']+=1
        for n in ('roots','td_rows','over100','emitted'):
            z[n]+=r[n]
        z['selfhit']+=len(r['self_hits']);z['hits']+=len(r['hits'])
        z['own_storm']+=r['storm_hits'][seat]
    return {k:dict(v) for k,v in out.items()}
def run(root,manifest,parent):
    root=Path(root).resolve();mf=Path(manifest);m=read(mf)
    need(m['schema']==SCHEMA and m['id']=='R114ArchivedCourseRecovery' and m['parent_receipt_sha256']==parent,'basis')
    f=verify_files(root,m);sha=lambda k:H(f[k].read_bytes())
    pinned,live=read(f['pin']),read(f['live'])
    need(all(live[k]==v for k,v in PINS.items()) and not pinned['baseline_drift'] and live['baseline_drift'] and live['upstream_delta']==DRIFT and not live['changed_originals'] and not live['unregistered'] and not live['fingerprint_mismatches'],'actual recovered three-way drift')
    r106=read(f['r106_summary']);reg106=read(f['r106_reg']);ind=read(f['r106_ind'])
    need(r106['registration_sha']==sha('r106_reg')==ind['report_sha'] and r106['independent_sha']==sha('r106_ind') and r106['motion_sha']==sha('r106_motion'),'R106 report links')
    keys=[f"{x['index']}-{s}-{a}" for x in reg106['maps'] for s in reg106['seats'] for a in reg106['modes']]
    rows=course(f['r106_reg'].parent,keys);need(len(rows)==12 and sum(r['td_rows'] for r in rows.values())==ind['counts']['td_rows']==1138,'R106 full coverage')
    for z in r106['facts']:
        k=z['game'];r=rows[k];need(z['trace_sha']==r['trace_sha'] and z['label_sha']==r['labels_sha'] and z['report_sha']==H((f['r106_reg'].parent/k/'report.json').read_bytes()) and z['points']==r['points'],'R106 binding')
    a106=aggregate(rows);need(a106['baseline']['win']==a106['route']['win']==4 and a106['baseline']['draw']==2 and a106['route']['loss']==2 and a106['route']['emitted']==0 and a106['baseline']['emitted']==3 and not r106['qualification']['train_route_corpus'],'no route admission')
    need(r106['results']['baseline']['active_wins']==1 and r106['results']['route']['active_wins']==0 and r106['results']['baseline']['motion']['wall_impeded_move_decisions']==88 and r106['results']['route']['motion']['wall_impeded_move_decisions']==0,'physical movement audit')
    r108=read(f['r108_gate']);need(r108['status']=='NOT_LAUNCHED' and r108['r106_registration_sha']==sha('r106_reg'),'R108 not launched')
    reg109=read(f['r109_reg']);fixture109=read(f['r109_fixture'])
    need(reg109['response']=='r109-public-v3-nearest-chase-fire-first-v1' and fixture109['registration_sha']==sha('r109_reg'),'R109 lawful responding source')
    keys109=[f"{x['index']}-{s}-{a}" for x in reg109['maps'] for s in reg109['seats'] for a in reg109['modes']]
    pair=course(f['r109_reg'].parent,['0-0-baseline','0-0-route'])
    need(len(keys109)==12 and pair['0-0-baseline']['points']==[50.0,50.0] and pair['0-0-route']['points']==[100.0,0.0] and pair['0-0-route']['storm_hits']==[0,3] and pair['0-0-route']['final_hp']==[3,0] and all(x['emitted']==0 and x['roots']==x['over100']==302 and not x['hits'] for x in pair.values()),'only first passive pair')
    beam=read(f['r110_beam']);x,y=beam['facts'][0]['arms'];need(beam['same_process_full_tree_pairs']==1 and x['mode']=='old' and y['mode']=='fast' and x['tree_sha']==y['tree_sha'] and x['nodes']==y['nodes']==345 and x['selected_path_sha']==y['selected_path_sha'] and beam['actual_archived_selected_equal']==2,'recorded matched beam')
    type_reg=read(f['r112_reg']);type_report=read(f['r112_report']);type_sum=read(f['r112_summary']);roots=read(f['r112_roots'])
    need(type_report['registration_sha']==sha('r112_reg') and len(roots)==type_sum['roots']==2520 and type_report['actual_branch_count']==type_sum['actual_finite_branches']==436380 and type_report['error_count']==type_sum['failed']==0,'finite types archive')
    def key(q):return tuple(q[z] for z in ('own','other','distance','angle'))
    need({key(q) for q in roots}==set(itertools.product(type_reg['types'],type_reg['types'],type_reg['distances'],type_reg['angles'])) and sum(len(q['short_fire_ids']) for q in roots)==type_sum['certified_actions']==7273,'finite registered root coverage')
    # Branch bytes are bound through manifest; actual complete key/damage coverage
    # was independently recomputed on recovery, not another referee run.
    partial=read(f['r98b_partial']);need(partial['registered_pairs']==16 and partial['completed_pairs']==len(partial['rows'])==4,'partial archive coverage')
    totals=[]
    for mode in ('guide','route'):
        a=0
        for q in partial['rows']:
            d=f['r98b_reg'].parent/q['key']/mode;r=read(d/'report.json');need(r==q[mode] and not r['terminal'] and r['td_rows']==0 and H((d/'trace.json.gz').read_bytes())==r['trace_sha'] and H((d/'frames.json.gz').read_bytes())==r['frames_sha'],'nonterminal partial bytes')
            a+=r['own_wall_frames']
        totals.append(a)
    need(totals==[128,55],'partial movement counts')
    return dict(schema='katatank-r114-storage-recovery-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),may_promote=False,scope='Archived own-rival synthetic courses, finite physical diagnostics and actual upstream comparison. No new games or source-equivalence approval; previously lost rows remain unknown. Independent recovery audit is a distinct agent, not external institution.',facts=dict(r106=dict(aggregate=a106,active_wins=[1,0],wall_impeded=[88,0],td_rows=1138,fit_admitted=False),r108='NOT_LAUNCHED',r109=dict(registered=12,complete=2,unknown=10,aggregate=aggregate(pair),active_wins=0,all_604_over100=True),r110=dict(matched_full_tree_pairs=1,nodes=345,old_seconds=x['actual_seconds'],new_seconds=y['actual_seconds'],speedup=x['actual_seconds']/y['actual_seconds'],teacher_only=True),r112=dict(roots=2520,actions=7273,branches=436380,reported_errors=0,continuous_guarantee=False,by_type=type_sum['by_type']),r98b=dict(registered=16,complete_short_pairs=4,wall_frames=[128,55],terminal_games=0),r113='No recoverable original evidence observed; not re-certified',upstream=dict(**PINS,drift=DRIFT,pinned_pass=True,live_pass=False),archive_sources=m['archive_sources'],originality=dict(baby_role='none for recovered own courses; R89 historical evaluation only',baby_action_labels=False)),open=[
    dict(id='RESPONSIVE_ACTIVE_COURSE',diagnosis='R106 route locally eliminated wall-impeded movement but lost both open controls, zero active route wins. R109 only one paired passive survival result and zero shots.',acceptance='Pre-register new responsive-safe own rival, genuinely active wins across both seats and distinct geometry, full terminal original C/tape/TD and timing; no promotion from passive survival.'),
    dict(id='FULL_PREPARATION_AND_JOINT_TARGETS',diagnosis='R112 finite type coverage differs by geometry; no trained strength or universal safety from 436380 branches.',acceptance='Record actual legal preparation type choices from tick0; real joint two-seat MCTS policy/value targets and terminal source replay; then evaluated learned public-only strategy.'),
    dict(id='UPSTREAM_CI',diagnosis='New official shuffle.py exclusion semantics plus previous deterministic validation differences; candidate original files unchanged, current upstream comparison red.',acceptance='Record exact upstream change; preserve global row IDs/window count for excluded historical data in any future dynamic shuffler adaptation, exclude only incoming samples, independently verify examples. Do not overwrite original master.'),
    dict(id='RECOVERABLE_BATCH_EVIDENCE',diagnosis='Cloud snapshot regressed, R113 missing and R109 only two registered games found.',acceptance='Persist each full tape, weights, registration, reports and receipt before further batches. Preserve incomplete denominator and no reconstruction from chat numbers.')
 ])
