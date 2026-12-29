"""Public R203 evidence-summary arithmetic only; not proof of the private replay."""
import hashlib,json
from pathlib import Path

THRESHOLDS=dict(net_extra_clean_active=4,layouts=3,strong_extra_clean_active=1,positive_clean_fire_rows=32,positive_games=4,strict_preinjury_hits=8,own_reflection_injury=0)
def need(x,msg):
    if not x: raise ValueError(msg)
def validate(doc):
    need(doc.get('round')=='R203' and doc.get('release')=='BLOCKED','nonpromoting round only')
    e=doc['r203_facts'];need(e['scope']=='2P own offline responsive training course; not Baby or deployment','course scope')
    need(e['games']==48 and e['registered_games']==48 and e['unique_owned_rows']==4745 and e['independent_physical_games']==48,'complete fixed48')
    modes=e['by_mode'];need(set(modes)=={'control','guide'},'arm scope')
    for k,v in modes.items():
        need(v['games']==24 and v['wins']+v['draws']+v['losses']==24 and 0<=v['clean_active']<=v['wins'] and 0<=v['strong_clean_active']<=v['clean_active'] and 0<=v['positive_clean_games']<=v['clean_active'] and v['own_hits']<=v['own_shots'],'true raw/clean/shot denominators')
    g,c=modes['guide'],modes['control'];f=e['teacher_facts'];need(f['net_extra_clean_active']==g['clean_active']-c['clean_active'] and f['strong_extra_clean_active']==g['strong_clean_active']-c['strong_clean_active'] and f['positive_clean_fire_rows']==g['positive_clean_fire_rows'] and f['positive_games']==g['positive_clean_games'] and f['strict_preinjury_hits']==g['strict_preinjury_hit_roots'] and f['own_reflection_injury']==g['own_reflection_injury']+c['own_reflection_injury'],'net clean and guide-only metrics')
    d=e['layout_net_clean'];need(len(d)==6 and sum(d)==f['net_extra_clean_active'] and sum(x>0 for x in d)==f['layouts'],'six fixed layout effects')
    need(e['fixed_teacher_thresholds']==THRESHOLDS,'original gate not altered')
    pred={k:(f[k]==v if k=='own_reflection_injury' else f[k]>=v) for k,v in THRESHOLDS.items()}
    need(e['teacher_checks']==pred and not all(pred.values()) and e['teacher_status']==e['approval_chain_status']=='FAIL','no score/net substitutions or false gate')
    need(g['wins']==8 and c['wins']==4 and g['clean_active']==7 and c['clean_active']==4 and f['net_extra_clean_active']==3 and [k for k,v in pred.items() if not v]==['net_extra_clean_active'],'actual single failed threshold, mixed win excluded')
    need(e['writer_executed'] is e['optimizer_authorized'] is e['training_admission'] is e['auto_deploy'] is False and e['optimizer_steps']==e['new_Baby_games']==e['official_submissions']==e['strict_deployment_valid_games']==0,'research not learning/deploying')
    history=doc['r202_recovery'];need(history['historical_expected']==70 and history['historical_exact']==59 and history['historical_missing']==11 and history['full_historical_private_verified'] is history['original_observation_planner_recovered'] is False,'unrecovered history not repaired by claims')
    need(doc['private_queue']['revision']==5 and doc['private_queue']['auto_deploy'] is False,'old authoritative queue not promoted')
    need(doc['automatic_feedback']['source_task_id']=='R203_DIAGNOSE_NET_EXTRA_CLEAN_ACTIVE' and doc['automatic_feedback']['writer_authorized'] is doc['automatic_feedback']['optimizer_authorized'] is False,'actual next task only')
    return True

def validate_source(root):
    d=Path(root)/'katatank'/'r203_final_research_source';m=json.loads((d/'SOURCE.json').read_bytes());need(m['registration_sha256']=='462be8876a74fd2d9386d8e86b2951080ffa4ba2dc2aea10d649c506463d5ba8' and m['gate_sha256']=='877c4d16aa002d813fe844523bd3e5dc50e09cd49e62e2fa2dc93acef1e7aba2','frozen registration/gate anchor')
    for name,h in m['source_sha256'].items(): need(hashlib.sha256((d/name).read_bytes()).hexdigest()==h,'copied exact source bytes: '+name)
    return True
