"""Original-C independent audit of actual type courses and two-seat teachers."""
import collections
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_r114_recovery_receipt import course
SCHEMA='katatank-r117-r118-reviewed-physical-course-v1'
def run(root,manifest,parent):
    m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R117R118RealTypeJoint' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(Path(root).resolve(),m);h=lambda k:H(f[k].read_bytes())
    r=read(f['type_reg']);a=read(f['type_independent']);p=read(f['type_producer']);result=read(f['type_result'])
    need(a['registration_sha']==p['report_sha']==h('type_reg') and a['source']==r['source']==p['source'] and not r['source']['dirty'],'actual frozen preparation study')
    expected=[f"{v['index']}-{s}-{k}" for v in r['maps'] for s in r['seats'] for k in r['modes']]
    rows=course(f['type_reg'].parent,expected);need(len(rows)==len(a['results'])==16 and p['counts']['td_rows']==255 and p['counts']['rerun_initial_searches']==16,'all registered natural terminal type games')
    by={z['key']:z for vs in result['factorial'].values() for z in vs};groups=collections.defaultdict(collections.Counter);seen=set()
    for x in a['results']:
        s=x['hero_seat'];k=f"{x['index']}-{s}-{x['hero_type']}";z=rows[k];q=by[k];g=groups[x['hero_type']+'-vs-'+x['rival_type']]
        need(k not in seen and x['points']==z['points'] and x['terminal_sha']==z['end_sha'] and x['labels']['rows']==z['td_rows'] and x['start_hp']==q['start_hp'] and x['final_hp']==q['final_hp'] and x['over100']==z['over100'] and not x['enemy_over100'],'actual matched independent type replay')
        seen.add(k);a0,b0=x['points'][s],x['points'][1-s];g['win' if a0>b0 else 'draw' if a0==b0 else 'loss']+=1
        g['own_shots']+=x['shots'][s];g['both_shots']+=sum(x['shots']);g['roots']+=z['roots'];g['over100']+=z['over100']
        need(x['storm']==x['selfhits']==[0,0] and sum(x['shots'])==len(x['events'])==x['disappeared'] and x['shots'][s]==q['shots']==q['hits'] and x['labels']['marginal_visits']==16*z['roots'],'original C physical events/labels')
        if a0>b0:
            need(x['hero_type']=='heavy' and x['rival_type']=='scout' and x['start_hp'][s]==5 and x['start_hp'][1-s]==3 and x['first_injury']<x['earliest_window'] and q['hits']==3,'three active but HP-confounded wins')
            g['victory_initial_hp_advantage']+=1
    need(seen==set(expected) and groups['heavy-vs-scout']['win']==3 and groups['heavy-vs-scout']['loss']==1 and groups['scout-vs-scout']['draw']==2 and groups['scout-vs-scout']['loss']==2 and groups['heavy-vs-heavy']['loss']==groups['scout-vs-heavy']['loss']==4,'actual fixed factorial')
    need(sum(z['both_shots'] for z in groups.values())==106 and sum(z['own_shots'] for z in groups.values())==47 and sum(z['over100'] for z in groups.values())==254 and sum(z['roots'] for z in groups.values())==255,'true full clocks and fire')
    b=read(f['joint_reg']);ind=read(f['joint_independent']);pub=read(f['joint_producer'])
    need(ind['registration_sha']==h('joint_reg') and ind['checkpoint_sha']==b['checkpoint_sha'] and not b['source']['dirty'] and len(ind['results'])==len(b['plans'])==len(pub)==4,'full two-seat independent registration')
    out=collections.defaultdict(collections.Counter)
    for j,x in enumerate(ind['results']):
        d=f['joint_reg'].parent/str(j);z=read(d/'report.json');t=read(d/'trace.json');n=z['rows'];g=out['guide' if x['mix']==.2 else 'control']
        need(t['source']==b['source'] and t['plan']==b['plans'][j] and x['terminal_sha']==z['terminal_sha'] and x['points']==z['points'] and x['tick']==z['ticks'] and x['labels']['rows']==n and x['over100']==z['over100'] and x['public_twins']==n,'actual full paired replay')
        for name,v in z['sha256'].items():need(H((d/name).read_bytes())==v,'changed full paired files')
        need(x['ambiguity']==[] and x['own_damage']==x['storm']==[0,0] and sum(x['shots'])==sum(x['enemy_damage'])==z['emitted_total']==len(x['events'])==x['disappeared'] and x['labels']['joint_visits']==16*z['roots'] and x['labels']['seat_edges']==32*z['roots'] and x['labels']['soft_illegal_zero'],'two-seat complete event and label independent proof')
        for v in ('offhint_visit','offhint_target','offhint_selected','hint_best','public_twins','battle_hints','over100'):g[v]+=x[v]
        g['rows']+=n;g['shots']+=z['emitted_total'];g['roots']+=z['roots'];g['joint_visits']+=x['labels']['joint_visits'];g['fire_targets']+=z['fire_target_rows']
    need(out['control']['rows']==146 and out['guide']['rows']==94 and out['control']['shots']==12 and out['guide']['shots']==13 and out['guide']['battle_hints']==out['guide']['offhint_visit']==34 and out['guide']['offhint_target']==32 and out['guide']['offhint_selected']==0 and out['guide']['hint_best']==33,'actual non-forced yet concentrated guide')
    need(sum(g['joint_visits'] for g in out.values())==1920 and sum(g['public_twins'] for g in out.values())==240,'full actual paired data')
    ci=read(f['prior_ci']);need(ci['commit']=='c4c358c142d391a5b39a7b6e7dcdd77deee32b8c' and ci['run']==52457863588 and ci['status']=='completed' and ci['conclusion']=='failure' and collections.Counter(z['conclusion'] for z in ci['jobs'])=={'success':1,'failure':5,'skipped':1},'prior actual remote failure')
    return dict(schema='katatank-r117-r118-reviewed-physical-course-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(type_groups={a:dict(v) for a,v in groups.items()},joint_guide={a:dict(v) for a,v in out.items()},joint_shadow_twin_rows=240,ci=ci,originality=dict(baby_role='not present',baby_action_labels=False,guide_origin='own public short-horizon geometry; fixed prior mix')),scope='Actual independent original-C replay of 16 own conditional games and four own joint teacher games. All type wins initial HP advantaged; same-type zero wins. Joint guide near-deterministic behavior is not autonomous improvement. Most teachers timeout, no Baby or official assessment.',may_promote=False,open=[
        dict(id='PREINJURY_ACTIVE_WINDOW',diagnosis='All three R117 active wins heavy vs scout with 5:3 starting HP; all first injured before own window. Same-type heavy 4/4 losses and scout 2 draws 2 losses. Type advantage alone not method breakthrough.',acceptance='Same-type, paired fresh original-C response diagnostics first demonstrate safe asymmetry before injury, then full active wins with timers and no self damage. Avoid repeating pure frontal contact.'),
        dict(id='GUIDE_ACTION_DISTRIBUTION',diagnosis='R118 two-sided true targets and 25 active hits with no selfhit, but all34 guided battle choices equal hint despite 34 alternative raw visit rows/32 alternative targets and actual sampled behavior. Near-deterministic low-temperature guide.',acceptance='All six actual joint games R115+R118 used without winner selection; same fixed sample order and actual original learner ablation, independent fresh-map public policy paired test. No new official match or promotion before stronger strict results.')])
