"""Actual old matched game replays and dual public legality, no new win."""
import collections,gzip,json
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r134-first-window-asymmetry-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R134ActualFirstWindowAsymmetry' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r=read(f['report']);g=read(f['gates']);old=read(f['original_summary']);reg=read(f['original_reg']);ind=read(f['original_ind']);ind2=read(f['independent'])
 need(not r['source']['dirty'] and not g['source']['dirty'] and r['source_registration_sha']==h('original_reg')==ind['registration_sha'] and r['source_summary_sha']==h('original_summary'),'registered historical original C scope')
 need(ind2['prior_independent_sha']==h('original_ind') and ind2['pair_count']==7 and ind2['decision_chain_rows']==5793 and ind2['dual_landmarks']==24 and ind2['candidate_checks']==720,'actual independent evidence and dual source predicate replay')
 pairs={(q['rival'],q['map'],q['seat']) for q in old['paired'] if q['both_valid']};need(len(pairs)==len(r['paired'])==7,'only valid matched old games')
 found={};oldrows={tuple(x['key']):x for x in ind['facts']}
 for q in r['paired']:
    k=tuple(q['key']);opp,i,s=k;need(k in pairs and k not in found and q['first_same_state_joint_divergence']==60 and q['shared_public_roots']==1,'same initial public roots diverge; do not claim later matched states')
    A=q['same_state_diff_contact'];B=q['same_state_diff_route'];need(A['state_sha']==B['state_sha'] and A['public_sha']==B['public_sha'] and A['actual_joint']!=B['actual_joint'],'actual first shared-state difference')
    p=f['report'].parent/('-'.join(map(str,k))+'.json.gz');need(H(p.read_bytes())==q['full_trace_sha'],'matching complete historical diagnosis')
    a=json.loads(gzip.decompress(p.read_bytes()))
    for name in ('contact','route'):
       x=a[name];y=oldrows[(i,s,name,opp)];result=x['result'];u=q[name]
       need(result['valid'] and y['valid'] and result['state_sha']==y['terminal_sha'] and result['score']==y['score']==u['score'] and result['clean_active_win']==y['active']==u['clean_active'] and result['trace_sha']==x['trace_sha']==u['trace_sha'] and result['terminal_hp']==u['terminal_hp'] and x['first_window']==u['first_window'] and x['first_own_emission']==u['first_own_emission'] and x['first_enemy_emission']==u['first_enemy_emission'],'exact old natural terminal and actual early gate')
       z=x['rows'];need(len(z)>0,'actual full historical decisions')
       if x['first_window'] is not None:need(x['first_window']==next(t['tick'] for t in z if t['fire_window']),'actual earliest window')
       for t in z:
          if 'short_rejection_counts' in t:need(sum(t['short_rejection_counts'].values())+len(t['short_ids'])==15 and len(t['short_candidate_reasons'])==15,'all 15 short predicates counted')
          else:need(result['first_damage'] is not None and t['tick']>result['first_damage'] and not t['fire_window'],'explicit non-preinjury diagnostic gap')
    found[k]=q
 need(set(found)==pairs,'no selection')
 dual={}
 for x in g['results']:
    k=(x['map'],x['seat'],x['arm']);need(k not in dual and x['first_window']==found[('graph',k[0],k[1])][k[2]]['first_window'],'actual first window matching historic rows')
    q=next(p for p in x['roots'] if p['tick']==x['first_window']);a,b=sorted(q['both'],key=lambda v:v['seat']!=k[1])
    need(len(q['both'])==2 and a['seat']==k[1] and b['seat']==1-k[1] and a['actual_emitted']==1 and a['legal_fire_ids'] and a['actual_request'] and a['distance']==b['distance'],'actual both public gate predicates')
    y=next(z for z in ind2['firsts'] if (z['map'],z['seat'],z['arm'])==k);need(y['tick']==x['first_window'] and y['first'] and [{key:t[key] for key in ('seat','distance','actual_action')} for t in y['both']]==[{key:t[key] for key in ('seat','distance','actual_action')} for t in (a,b)] and [t['ids'] for t in y['both']]==[a['legal_fire_ids'],b['legal_fire_ids']] and [t['reasons'] for t in y['both']]==[a['short_rejection_counts'],b['short_rejection_counts']] and [t['emitted'] for t in y['both']]==[a['actual_emitted'],b['actual_emitted']],'independent 720 predicate evaluations, actual firsts')
    dual[k]=(x['first_window'],a,b)
 need(set(dual)=={(i,s,a) for i,s in ((1,0),(2,1)) for a in ('contact','route')},'both active keys and matched route controls')
 c1,a,b=dual[(1,0,'contact')];need(c1==536 and a['legal_fire_ids']==[30,32] and not b['legal_fire_ids'] and b['short_rejection_counts']=={'short_bound_lt4:enemy_wall_reachable':15} and b['actual_emitted']==0 and found[('graph',1,0)]['contact']['first_enemy_emission']==540,'first key actual asymmetry')
 c2,a,b=dual[(2,1,'contact')];need(c2==468 and a['legal_fire_ids']==[34] and not b['legal_fire_ids'] and b['short_rejection_counts']=={'release1:enemy_reachable_disk_not_inside_projectile_contact':15} and b['actual_emitted']==0 and found[('graph',2,1)]['contact']['first_enemy_emission'] is None,'second key actual asymmetry')
 for i,s,t in ((1,0,496),(2,1,480)):
    tick,a,b=dual[(i,s,'route')];need(tick==t and b['legal_fire_ids'] and b['actual_emitted']==1 and found[('graph',i,s)]['route']['score']==50,'actual synchronized old route draws')
 return dict(schema='katatank-r134-first-window-asymmetry-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(old_pairs=7,historical_tapes=14,independent_decision_rows=5793,independent_dual_landmarks=24,independent_short_candidate_checks=720,first_same_public_root_divergence=60,contact_own_first_window=[536,468],contact_enemy_first_emission=[540,None],route_both_window=[496,480],actual_new_games=0,actual_new_training_steps=0),scope='Actual 7 historic valid pairs, both share only initial battle decision. In two clean active wins, original public V3 offers first own legal fire while actual own-response opponent is denied. Corresponding route reaches simultaneous own and opponent legal windows and mutual death. No new game, no causal matched intervention after divergence, no universal no-fire theorem, no inference about Baby behavior.',may_promote=False,open=[
    dict(id='ORDINARY_LONG_RANGE_TRANSFER',diagnosis='R134 two observed own active games first certified opportunities are asymmetric; static quick route creates simultaneous legal exchanges. All seven valid paired histories diverged at battle tick60, so later snapshots are not controlled counterfactuals.',acceptance='Preregister actual matched original joint search/complete natural PVT/TD course with fixed true own responsive opponents and soft opt-in public asymmetry prior against direct-contact control, preserve actual root visits/behavior and all clocks/denominators; independently evaluate new ordinary maps. Avoid treating certificate refusal as impossibility or extrapolation to Baby.')
 ])
