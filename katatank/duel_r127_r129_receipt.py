"""Completed original no-warmup factorial and separate failed transfer."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_r123_r125_receipt import full_local
SCHEMA='katatank-r127-r129-original-factorial-transfer-v1'
def run(root,manifest,parent):
    root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R127R129RealWinsNoTransfer' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
    r=read(f['reg']);g=read(f['gate']);i=read(f['ind']);old=read(f['old_reg']);base=f['reg'].parent;oldbase=f['old_reg'].parent
    need(g['registration_sha']==i['registration_sha']==h('reg') and g['source']==r['source'] and not r['source']['dirty'] and not g['allow_transfer'] and all(not z['passes'] for z in g['arms'].values()) and r['transfer_sha']==h('closed_plan')==i['transfer_plan_sha'] and i['old_audit_sha']==h('old_audit'),'original failed gate and SHA-only closed plan')
    for k,sha in r['references'].items():need(H((oldbase/k).read_bytes())==sha,'actual same old source/weights/order')
    maps={q['index']:q['map_sha256'] for q in read(f['old_maps'])};arms={};actual={}
    for a in ('low','high'):
        p=base/a;z=read(p/'report.json');pre=read(oldbase/a/'report.json');step=[json.loads(q) for q in (p/'steps.jsonl').read_text().splitlines()];oldstep=[json.loads(q) for q in (oldbase/a/'steps.jsonl').read_text().splitlines()]
        need(z['registration_sha']==h('reg') and z['source']==r['source'] and z['trained_sha']==H((p/'trained.ckpt').read_bytes()) and z['stats_sha']==H((p/'steps.jsonl').read_bytes()) and z['samples']==7680 and z['steps']==len(step)==len(oldstep)==960 and z['first_batch_exact_losses_and_head_gradient'] and z['clipped']==0 and z['warm_wd']==z['no_warmup_wd'] and all(abs(x*20-y)<1e-14 for x,y in zip(z['warm_lr'],z['no_warmup_lr'])),'real original single boolean training')
        for x,y in zip(step,oldstep):
            need(all(x[k]==y[k] for k in ('step','game','rows','samples','lookahead_counter','fire_target_rows')) and x['research_lr']==z['no_warmup_lr'] and x['research_wd']==z['warm_wd'] and x['research_clip_cap']==z['clip_cap'] and x['research_preclip_norm']<=z['clip_cap'] and abs(.93*x['policy_loss_sum']+.6*x['value_loss_sum']+.6*x['td_loss_sum']-x['loss_sum'])<.002,'actual same original schedule')
        margin=z['final_diag']['mean_target_margin'];past=pre['final_diag']['mean_target_margin'];need(margin<past-.1 and g['arms'][a]['margin']==margin and g['arms'][a]['warm_margin']==past and sum(x['fire_target_rows'] for x in step)==z['fire_target_exposures'],'actual gate failure, not reinterpret')
        q=read(base/'dev'/a/'report.json');need(q['registration_sha']==h('reg') and q['model_sha']==z['trained_sha'] and q['source']==r['source'],'actual fixed dev matches')
        actual[a]=full_local(base/'dev'/a,q['facts'],maps,z['trained_sha'],r['source'])
        winners=[x for x in q['facts'] if x['score']==100];need({(x['index'],x['seat']) for x in winners}=={(0,0),(2,0),(3,1)} and all(x['active_clean_win'] and x['hits']==3 and x['storm']==[0,0] for x in winners),'actual active winning keys')
        arms[a]=dict(steps=960,samples=7680,margin=margin,warm_margin=past,fire_exposures=z['fire_target_exposures'],trained_sha=z['trained_sha'])
    need(all(z['wins']==3 and z['losses']==5 and z['shots']==z['hits']==11 for z in actual.values()),'actual same-key improvement')
    t=read(f['new_reg']);ind=read(f['new_ind']);su=read(f['new_summary']);mnew={q['index']:q['map_sha256'] for q in read(f['new_maps'])};newbase=f['new_reg'].parent
    need(t['old_failed_gate_sha']==h('gate') and t['old_gate']==g['arms'] or t['old_failed_gate_sha']==h('gate') and t['old_gate']==g,'separate diagnosis keeps red prior gate')
    need(t['maps_sha']==h('new_maps') and t['connectivity_sha']==h('new_connectivity') and ind['registration_sha']==h('new_reg') and len(mnew)==4 and not (set(mnew.values())&set(maps.values())) and not t['source']['dirty'] and len(ind['geometry'])==4 and all(x['bound']>16 for x in ind['geometry']),'actual independent map and connectivity')
    new={}
    for a in ('warm-low','warm-high','no-warm-low','no-warm-high'):
        q=read(newbase/a/'report.json');md=t['models'][a]['sha'];side=a.rsplit('-',1)[1];expect=arms[side]['trained_sha'] if a.startswith('no-') else read(oldbase/side/'report.json')['trained_sha'];need(md==expect==q['model_sha'] and q['registration_sha']==h('new_reg') and q['source']==t['source'],'exact same four frozen actors')
        new[a]=full_local(newbase/a,q['facts'],mnew,md,t['source']);new[a]['storm']=su['results'][a]['all']['storm'];new[a]['prior_decisions']=su['results'][a]['all']['pre_damage_decisions']
    need([new[a]['shots'] for a in ('warm-low','warm-high','no-warm-low','no-warm-high')]==[2,2,0,0] and all(x['losses']==8 and x['shots']==x['hits'] for x in new.values()) and sum(x['prior_decisions'] for x in new.values())==5208,'actual failed farther transfer')
    return dict(schema='katatank-r127-r129-factorial-transfer-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(trained_arms=arms,actual_seen_dev=actual,old_gate_pass=False,closed_plan_only_hash=True,actual_independent_transfer=new,strict_prior_decisions_without_window=5208,origin=dict(baby_role='not present',baby_action_labels=False)),scope='R127 genuine original no-warmup factorial, active net own wins on previously seen development maps only; all wins favorable initial HP, no earlier window. Old preregistered margin gate failed, original closed transfer plan hashed but not opened. Separate R129 new actual middle/ordinary transfer all32 losses, no Baby, no promotion.',may_promote=False,open=[
        dict(id='ORDINARY_LONG_RANGE_TRANSFER',diagnosis='R127 original boolean yields 3:5 clean active local dev per arm, but R129 separate new middle/full size maps all32 fail; warm two shots/arm, no-warm none and 5208 strictly prior decisions zero windows. Favored initial HP and near course did not transfer.',acceptance='Physically validate public ordinary maze path progress, wall constraints and actual dynamic responder engagement in independent new full games; source PVT teacher data from complete ordinary starts only after improved active window or clean net win. No repeat of near-course-only dose.'),
        dict(id='PREINJURY_POLICY_ARGMAX',diagnosis='Current source/optimizer factorial improves postinjury near behavior only, not prior safe onset. Original margin gate remains failed; separate later test not a retrospective pass.',acceptance='Test mathematically verified new public action-geometry feature inputs with equal fresh initialization and same actual labels/optimizer; require valid new active wins and earlier true hits, no self harm, honest actual timing.')
    ])
