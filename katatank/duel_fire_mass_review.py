"""Analyze measured legal-action group probabilities on a generated course.
Only the exact existing model and actual traced windows may be summarized.
"""
import json,math,statistics
from pathlib import Path
from katatank.duel_course_review import H,inside,need,read
def run(root,mf,parent):
 root=Path(root).resolve();m=read(mf)
 need(m['schema']=='katatank-own-course-fire-mass-v1' and m['parent_receipt_sha256']==parent,'wrong parent or type')
 art={}
 for k,ref in m['artifacts'].items():
  f=inside(root,ref['file']);need(H(f.read_bytes())==ref['sha256'],'wrong artifact: '+k);art[k]=f
 d=read(art['diagnosis']);decision=read(art['decision']);model=H(art['weights'].read_bytes());need(d['model_sha']==model and not d['source']['dirty'],'model or source mismatch')
 raw={k:read(art[k])['facts'] for k in ('natural','forced')};need(all(H(art[k].read_bytes())==d['original_reports'][k] for k in raw),'wrong original arms')
 keys={(k,r['index'],r['seat']):r for k,rows in raw.items() for r in rows};need(len(keys)==len(d['facts'])==d['replayed_games'],'missing game')
 rr=[];calls=0;seen=set()
 for g in d['facts']:
  key=(g['kind'],g['index'],g['seat']);need(key in keys and key not in seen,'unregistered game');seen.add(key);r=keys[key]
  need(g['original_tape_sha256']==r['tape_sha'] and g['terminal_sha']==r['terminal_sha'] and g['trace_sha']==r['trace_sha'] and r['model_sha']==model,'replay mismatch')
  ticks={x['tick'] for x in r['windows']};need(len(ticks)==len(g['windows']) and ticks=={x['tick'] for x in g['windows']},'window set mismatch')
  calls+=g['decisions']
  for x in g['windows']:
   f,h=x['fire_mass'],x['hold_mass'];b=x['baseline_action'];need(x['map']==r['map'] and x['original_tape_sha256']==g['original_tape_sha256'] and len(x['baseline_action'])>0 and x['legal_fire']>0 and x['legal_hold']>0,'wrong visible root')
   need(all(math.isfinite(t) and 0<=t<=1.000002 for t in (f,h,x['max_p_fire'],x['max_p_no_fire'])) and abs(f+h-1)<.000002 and f+.000002>=x['max_p_fire'] and h+.000002>=x['max_p_no_fire'],'invalid probabilities')
   need(x['same_motion_fire_action']==dict(b,fire=True) and bool(x['grouped_action'].get('fire',False))==(f>h),'group winner or paired motion inconsistent');rr.append(x)
 need(calls==d['verified_decisions'] and len(rr)==d['windows_total'] and bool(rr),'incomplete decisions')
 changes=sum(x['grouped_action']!=x['baseline_action'] for x in rr);denials=sum(not x['same_motion_fire_allowed'] for x in rr);rates=[x['fire_mass'] for x in rr]
 if not changes:need(decision['state']=='no-grouped-batch' and not decision['new_games'],'wasted or mislabeled new match')
 facts=dict(windows=len(rr),unique_maps=len({x['map'] for x in rr}),verified_decisions=calls,fire_mass_min=min(rates),fire_mass_max=max(rates),fire_mass_median=statistics.median(rates),changed_actions=changes,same_motion_fire_rejected=denials,new_games=decision['new_games'])
 tasks=[]
 if max(rates)<.5:tasks.append(dict(id='LEARN_FIRE_MASS',diagnosis='Even summed over legal fire actions the frozen policy assigns less than half its mass to that group on all measured windows.',acceptance='Use genuine new training maps to learn a calibrated conditional firing preference; grouped argmax alone cannot repair these measurements.'))
 if denials==len(rr):tasks.append(dict(id='JOINT_MOVEMENT_FIRE',diagnosis='Flipping just the fire bit would yield an uncertified action in every measured opportunity.',acceptance='Train or compare entire allowed movement/turn/fire actions, and preserve the old baseline actions on no-window states. Do not weaken the public certificate.'))
 if not tasks:tasks.append(dict(id='VERIFY_ON_FRESH_COURSE',diagnosis='This limited failure pattern did not trigger.',acceptance='Freeze a new evaluation; these existing processed course geometries are not independent blind validation.'))
 return dict(schema='katatank-fire-mass-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(mf).read_bytes()),scope='previously inspected generated practice with own rival, not ordinary or Baby',facts=facts,open=tasks,may_promote=False)
