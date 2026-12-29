"""Scoped cap-randomization math and finite actual conditioned interface."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r136-cap-and-conditioned-finite-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R136CapAndConditionedFinite' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r=read(f['cap_reg']);z=read(f['cap']);w=read(f['math']);a=read(f['condition']);ar=read(f['condition_reg'])
 need(z['registration_sha']==h('cap_reg') and z['math_sha']==h('math') and r['source']==z['source'] and not r['source']['dirty'] and r['old_report_sha']==h('eight_profile') and r['weight_sha']==h('model') and r['source_blob_oids']=={'cpp/program/play.cpp':'0cf3f02e5c6cdfec4a1d42574006e51169e41010','cpp/configs/training/selfplay1.cfg':'100a60d9cd5a4c43bc3cd4f47f2521cfad4013fb','cpp/dataio/trainingwrite.cpp':'8a77a7efc101252bf66ae3f16a36f65fc0d71294'},'actual source and pinned original cap reference')
 need(len(z['facts'])==4 and w['initial']==[1,0,0,0] and w['final_expectation']==w['independent_closed_form']==[0.6428571343421936,0.3571428656578064,0.0,0.0] and w['negative_controls']==7,'only synthetic explicit surprise weight math')
 budgets=collections.Counter();cheap=0;changes=0;clocks=collections.defaultdict(list)
 for i,x in enumerate(z['facts']):
    p=f['cap'].parent/f'root{i}.json';t=read(p);need(x['index']==i and x['evidence_sha']==H(p.read_bytes()),'actual root file')
    for arm in ('full','mixed'):
       u=t['arms'][arm];q=u['proof'];c=x['arms'][arm]['cap'];b=c['budget'];need(q['cap']==c and len(u['times'])==2 and sum(v for _,v in q['joint'])==b and all(sum(j)==b for j in q['raw']),'actual cap and real joint visits')
       for s in (0,1):
          cnt=collections.Counter()
          for act,v in q['joint']:cnt[act[s]]+=v
          need([cnt[j] for j in range(37)]==q['raw'][s],'actual marginal counts')
       need(c['cheap']==(arm=='mixed' and x['draw']<.75) and (c['initial_row_weight'],c['noise'],c['temperature'],c['coverage'],b)==((0.,False,1.,False,8) if c['cheap'] else (1.,True,1.1,True,16)),'experiment cap actual draw/noise/root coverage')
       cheap+=c['cheap'];budgets[arm]+=b;clocks[arm]+=x['arms'][arm]['times']
    changes+=x['arms']['full']['action']!=x['arms']['mixed']['action']
 need(budgets=={'full':64,'mixed':40} and cheap==3 and changes==3 and abs(sum(clocks['full'])-z['full_ms'])<1e-5 and abs(sum(clocks['mixed'])-z['mixed_ms'])<1e-5,'true actual four-root clock scope not whole game throughput')
 need(a['registration_sha']==h('condition_reg') and ar['checkpoint_sha']==h('model') and a['model_fingerprint']=='b02c43942383a2df82ff14ed8accfcb8576ea34a1756ed77397a679b0fed02c0' and len(a['proofs'])==2,'finite historical public interface only')
 edges=off=nearest=0
 for p in a['proofs']:
    need(p['own_visit_sum']==sum(p['exact_own_visits'])==8 and p['opponent_visits_count']==0 and p['opponent_policy_label'] is None and p['processed_nonzero']==4 and p['all_edges_independent_original_C_replayed'] and p['terminal_labels'] is None and p['td_labels'] is None,'no fabricated other labels or finite terminal target')
    edges+=len(p['edges']);off+=p['response_off_grid'];nearest+=p['nearest_v3_rejected']
 need(edges==14 and off==8 and nearest==6,'actual off-grid own response finite proof')
 return dict(schema='katatank-r136-cap-and-conditioned-finite-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(original_cap_root_visits=64,experimental_actual_cap_visits=40,cheap_draws=3,fixed_root_action_changes=3,clock_ms_full=z['full_ms'],clock_ms_mixed=z['mixed_ms'],synthetic_surprise_weight=w['final_expectation'],conditioned_roots=2,conditioned_actual_own_visits=16,conditioned_real_edges=14,off_grid_responses=8,nearest_v3_rejected=6,actual_new_games=0),scope='Four archived real roots actual original-style cap draw and distinct experimental cheaper search, original source pins verified. Synthetic surprise reweight math only, no whole-game TD or throughput/strength. Two separate actual finite original-C own conditioned roots verify continuous self-owned response with no fake second policy labels; no new terminal/TD. This is not R137 full-game off-grid proof.',may_promote=False,open=[
    dict(id='ORIGINAL_CAP_RANDOMIZATION',diagnosis='Actual four-root scaled cap64→40 search and original-style cheap no-noise/initial weight0 math tested; three chosen actions changed. No complete root sequence or actual measured per-row policy/value surprise; original tree reuse, FPU and reanalysis not fully adapted.',acceptance='Retain real full/cheap actual search values and action tape over natural games; independently compute actual original survivor/surprise target weights and sampling before enabling in trainer; verify performance without pretending same strength.'),
    dict(id='NATIVE_OPPONENT_RESPONSE_COVERAGE',diagnosis='Two original-C finite conditioned roots have 8 true off-grid own responses, 14 actual expanded edges and no fabricated opposing labels; full natural proof and learning scope handled separately (not inferred here).',acceptance='Retain exact public-only raw response sources, true original own root visits/processed PVT and final natural TD; do not turn finite interface into standard wins.')
 ])
