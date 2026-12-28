"""Carry real 2P evidence and open priorities into the next session.
Do not accept strength by configuration, by a CI badge, by missing matches or
by successful fixture labels. Private game traces never enter this ledger.
"""
import argparse,hashlib,json,re
from pathlib import Path
def follow(s,dev):
    must=[]
    def add(id,task):must.append(dict(id=id,state='open',task=task))
    if s.get('valid')!=s.get('games'):add('invalid','Retain each invalid row. Retry its exact setup/seat serially, without dropping either record.')
    if s.get('self_hits',0) or s.get('selfshot_deaths',0):add('safety','Replay damage by projectile owner, victim, ricochet count and exact referee hash. Reject any self-damage.')
    if not s.get('own_shots',0):add('never_fired','Run duel_fire_funnel: rank raw prior, quantify safe-window coverage, action selection, cooldown/slots and actual emitted projectiles; train positive physical timing windows.')
    if not s.get('hits_on_opponent',0) or not s.get('WDL',{}).get('win',0):add('real_offense','Generate safe attacking/approach experience and train on own native referee outcomes, mixed real self-play + graduated practice + unmodified Baby. Re-run frozen mirrored development and timing; never count fixtures or a different policy as a real win.')
    if s.get('WDL',{}).get('win',0):add('replicate','Freeze the exact source/tree, weights and any policy wrapper; replicate wins on several maps with both seats and report all losses, draws, timeouts and own damage before blind evaluation.')
    if not dev:add('not_blind','Keep formal holdout unopened until every development gate and source reviewer clears.')
    return must
def build(root):
    root=Path(root);e={}
    def load(k,p):
        f=root/p
        if not f.is_file():raise ValueError('missing required evidence: '+p)
        z=json.loads(f.read_bytes());e[k]=dict(file=p,sha256=hashlib.sha256(f.read_bytes()).hexdigest());return z
    s3=load('s3','mixed-s3/report.json');sf=load('s3_per_decision','funnel-s3/report.json');s4=load('timing_backbone','timing-s4/report.json');h=load('timing_shape','timing-head/head.json')
    s3dev=load('s3_native','mixed-s3-verdict.json');v=load('timing_native','timing-s4-verdict.json');hy=load('timing_hybrid','timing-guide-verdict.json')
    def trim(z):return {k:w for k,w in z.items() if k!='details'}
    summaries={'s3_nn':trim(s3dev),'s4_nn':trim(v),'s4_plus_public_guide_plus_timing_head':trim(hy)}
    if (root/'flight-sniper-verdict.json').exists():summaries['full_flight_sniper_hybrid']=trim(load('full_flight','flight-sniper-verdict.json'))
    keys=[k for k in summaries if k!='s3_nn'];tasks=[];seen=set()
    for k in keys:
        for task in follow(summaries[k],False):
            if task['id'] not in seen:tasks.append(task);seen.add(task['id'])
    tasks.append(dict(id='independent',state='blocked',task='Separate pinned controller rejects experimental ref before semantic tests. Require an independently approved exact ref/SHA. Keep live upstream drift red; do not weaken guard or modify pristine master.'))
    return dict(schema='katatank-round-evidence-v1',scope='2P offline, practical scope only; numeric fixture and true-match metrics kept separate',release='BLOCKED',evidence=e,results=summaries,real_mixture=s3['mixture'],reasons=sf['attribution'],raw_fire_metrics=sf['metrics'],raw_fire_probability=sf['mean_raw_fire_probability'],timing_backbone_holdout={'before':s4['before'],'after':s4['after']},timing_geometry_holdout={'before':h['before'],'after':h['after']},next=tasks,constraints=['Use only cloud CPU, no official games or submissions.','Do not copy, rename or tune Baby source, architecture, policy, model weights or action outputs into own strategy. Public high-level references and selected initial parameters are allowed if separately cited, independently justified against referee physics and compared with an independently trained/held-out version. No Baby parameter was used for this round.','No hidden referee data in actor. No issue, timing loss or source drift may be silently dropped or relabelled.'])
def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence-root',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=build(a.evidence_root)
    with open(a.out,'x') as f:json.dump(r,f,ensure_ascii=False,indent=2);f.write('\n')
if __name__=='__main__':main()
