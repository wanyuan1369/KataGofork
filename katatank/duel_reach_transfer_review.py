"""Do not train on fixed original-development opponent tapes. Validate a
before-injury movement intervention before registering it as diagnostic only."""
from pathlib import Path
import json,collections,re
from katatank.duel_course_review import inside,need,read,H
from katatank.contract import BATTLE_ACTIONS
SCHEMA='katatank-existing-development-motion-intervention-v1'
def is_fire(i):return 7<=i<7+len(BATTLE_ACTIONS) and bool(BATTLE_ACTIONS[i-7][2])
def check_variant(v,s,window):
 need(window['own_bullets']==0 and v['request']==1 and v['emitted']==sum(x['emitted'] for x in v['root_clock'])==1,'confounded or missing birth')
 steps=v['steps'];need(steps and steps[0]['action']==v['root_fire_action'] and is_fire(v['root_fire_action']) and all(not is_fire(x['action']) for x in steps[1:]),'false multiple fire origins')
 ev=[e for step in steps for e in step['events']];a=sum(e['owner']==s and e['victim']==1-s for e in ev);b=sum(e['owner']==s and e['victim']==s for e in ev)
 need(a==v['own_hits'] and b==v['self_hits'] and a+b<=1,'contact attribution')
 need(v['terminal']!=v['terminal_unknown'] and (v['scores'] is not None)==v['terminal'],'truncation or scores')
 if not v['terminal']:return 'unknown'
 a,b=v['scores'][s],v['scores'][1-s];return 'win' if a>b else 'loss' if a<b else 'draw'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch('[A-Za-z0-9-]{1,50}',m['id']),'foreign basis');files={}
 for k,v in m['artifacts'].items():
  f=inside(root,v['file']);need(H(f.read_bytes())==v['sha256'],'corrupt '+k);files[k]=f
 reg=read(files['registration']);rep=read(files['report']);source=read(files['ordinary']);need(not reg['source']['dirty'] and H(files['registration'].read_bytes())==rep['registration_sha']=='ff3fd8fd30221ded1c6f69b2f2e11f991e1de9a473ce34de292ae6b98982c7d1' and H(files['report'].read_bytes())=='c04d557f221398c706139c002fea3d6f800e8946cf2c8665ab7a8f2d80c0bd0d' and H(files['ordinary'].read_bytes())==reg['refs']['conclusion'] and H(files['matches'].read_bytes())==reg['refs']['matches'],'registered studies')
 orig={(q['model'],q['map'],q['seat']):q for q in map(json.loads,files['matches'].read_bytes().splitlines()) if q['valid']};need(len(orig)==71,'ordinary origins');expected={str(k['index'])+'-'+str(k['seat']) for k in reg['keys']};need(set(files)=={'registration','report','ordinary','matches'}|expected and len(reg['missing'])==1 and rep['missing']==reg['missing'],'key coverage')
 counts=collections.Counter();terminal=collections.Counter();outcomes=collections.Counter();geo=set();seatset=set();registered_rows={x['file']:x for x in rep['rows']}
 for key in reg['keys']:
  name=f"{key['index']}-{key['seat']}";f=files[name];r=read(f);seat=key['seat'];z=orig[(key['model'],key['map'],seat)];tp=inside(root,'r68-ordinary-96/'+key['model']+'.jsonl.tapes/'+key['map']+'-'+str(seat)+'.json')
  need(key==r['key'] and H(f.read_bytes())==registered_rows[f.name]['sha'] and H(tp.read_bytes())==key['tape_sha']==z['tape_sha'] and source['models'][key['model']]['source_log_sha']==z['source_log_sha'],'native key')
  need({a['stage'] for a in r['stages']}=={'traffic','approach'} and len(r['stages'])==2,'conditional strata')
  for a in r['stages']:
   nm=a['stage'];steps=a['movement_steps'];moves=a['movement_sequence'];start=a['anchor'];win=a['window'];ids=a['window_fire_ids'];need(start==key['anchors'][nm] and [x['action'] for x in steps]==moves and len(moves)<=24 and win['tick']==start['tick']+4*len(moves),'moved schedule')
   for i,x in enumerate(steps):need(x['tick']==start['tick']+4*i and not is_fire(x['action']) and x['legal_mask'][x['action']] and all(e['victim']!=seat for e in x['events']),'motion illegality or before damage')
   need(start['own_hp']==win['own_hp'] and a['found_preinjury_window']==bool(ids) and all(is_fire(q) for q in ids) and a['baseline_preinjury_windows']==0,'false before-damage contrast')
   counts[nm]+=1;counts[nm+'-success']+=bool(ids);counts['children']+=a['search_stats'].get('native_children',0);counts['exact']+=a['search_stats'].get('mask_checked',0)
   if ids:geo.add(key['map']);seatset.add(seat)
   need([v['root_fire_action'] for v in a['variants']]==ids[:3],'wrong compared actions')
   for v in a['variants']:
    terminal[check_variant(v,seat,win)]+=1;outcomes.update({k:v[k] for k in ('emitted','own_hits','self_hits')})
 need(all(rep['by_stage'][k]==dict(total=counts[k],found=counts[k+'-success']) for k in ('traffic','approach')) and rep['unknown']==terminal['unknown'] and rep['hits']==outcomes['own_hits'] and rep['self_hits']==outcomes['self_hits'] and rep['emitted']==outcomes['emitted'] and rep['variants']==sum(terminal.values()),'aggregate')
 facts=dict(available_keys=len(expected),unknown_keys=len(reg['missing']),stages=dict(counts),maps_with_window=len(geo),seats_with_window=sorted(seatset),variant_events=dict(outcomes),conditional_ends=dict(terminal))
 return dict(schema='katatank-fixed-motion-v3-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=facts,scope='Fixed known opponent commands, horizon24, frontier width2. No newly executed opponent; not formal blind, training data, or proof of global reach.',may_promote=False,open=[dict(id='RESPONSIVE_EARLY_WINDOW_TRANSFER',diagnosis='The fixed opponent continued its recorded actions even after the hero moved differently; 11/15 near roots found a window, zero of 15 distant roots did. None establishes a real standard win.',acceptance='Measure on separately generated course geometry and own responsive players, train from legal executed game actions or actual search targets, freeze student, then evaluate responsive native original opponent and retain every timeout.')])
