"""Actual finite hint-only own game pressure screen, no fabricated TD."""
from pathlib import Path
import gzip,json
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r98-longwall-pressure-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R98LongwallPressure' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 a,b=read(f['summary']),read(f['register']);need(a['source']==b['source'] and not a['source']['dirty'] and a['registration_sha']==h('register') and a['baby_role']==b['baby_role']=='not_present' and b['max_decisions']==72 and len(b['maps'])==2 and len(a['pairs'])==4,'frozen actual screen')
 facts=[];seen=set();rows=0
 for v in a['pairs']:
    key=(v['index'],v['seat']);need(key not in seen and key[0] in (0,1) and key[1] in (0,1),'complete paired strata');seen.add(key)
    q={}
    for arm in ('guide','route'):
        x=v[arm];p=f['summary'].parent/f'{key[0]}-{key[1]}-{arm}'
        need(x==read(p/'report.json') and H((p/'trace.json.gz').read_bytes())==x['trace_sha'] and H((p/'frames.json.gz').read_bytes())==x['frames_sha'],'complete archived actual finite paths')
        need(x['roots']==72 and x['frames']==288 and not x['terminal'] and x['stop']=='decision-cap' and x['points'] is None and x['own_hp']==3 and x['shots']==x['effective_hits']==x['self_hits']==x['preinjury_windows']==x['pvt_rows']==x['td_rows']==0 and x['first112'] is None and x['first_damage'] is None,'not a completed game or terminal target')
        rows+=x['roots'];q[arm]=x
    facts.append(dict(index=key[0],seat=key[1],shape=v['shape'],own_wall_frames=[q[t]['own_wall_frames'] for t in ('guide','route')],longest=[q[t]['preinjury_longest_wall'] for t in ('guide','route')],remaining_route_distance=[q[t]['route_end']['distance'] for t in ('guide','route')],route_length_gain=q['guide']['route_end']['distance']-q['route']['route_end']['distance']))
 need(rows==576 and a['old_pressure_pairs']==0 and a['pressure_passed_pairs']==0 and a['pvt_rows']==a['td_rows']==0 and all(z['longest'][0]<60 and z['route_length_gain']>0 for z in facts),'actual gate not reached')
 return dict(schema='katatank-r98-longwall-pressure-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(pairs=facts,finite_paths=8,hint_only_roots=rows,actual_old_pressure_pairs=0,pvt_rows=0,td_rows=0,origin=dict(baby_role='not_present',baby_action_labels=False,weight_updates=0)),scope='All eight paths fixed cap. Finite sampled geometric progress improved with route despite extra walls; original pressure threshold not reproduced and no legal window/hit. Not actual game victory or training, do not promote.',may_promote=False,open=[dict(id='WALL_ROUTE_BEFORE_FIRST_WINDOW',diagnosis='R98 long-wall independent hint-only pressure screen did not meet preset old long wall trigger; new improves sampled graph route remaining distance but more walls and no actual shot opportunity. All eight finite paths without terminal TD. Not proof against long historical stall nor strength.',acceptance='Use separately preregistered historical old original C stalled roots only for geometry diagnostic against own response; no Baby future actions or labels. Then independent new actual wall-rich original search complete-game course if causal improvement passes.')])
