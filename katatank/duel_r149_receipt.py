"""Frozen pure NN prior sampling vs argmax, all actual known-map failures."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.contract import BATTLE_ACTIONS
SCHEMA='katatank-r149-frozen-prior-paired-development-v1'
def turn(i):return i>=7 and bool(BATTLE_ACTIONS[i-7][1])
def enc(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R149FrozenPolicySampling' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r=read(f['registration']);z=read(f['summary']);a=read(f['independent']);maps=read(f['maps']);old=read(f['old']);need(not r['source']['dirty'] and r['source']==a['source'] and a['registration_sha']==h('registration') and a['source_summary_sha']==h('summary') and r['old_report_sha']==a['original_R139_report_sha']==h('old') and r['model_sha']==a['model_sha']==h('student') and r['maps_sha']==h('maps') and r['temp']==r['only_below_prob']==1.,'fixed prior, source, model and already played geometry')
 I={y['key']:y for y in a['results']};R={(x['index'],x['seat'],x['arm']) for x in r['roster']};need(len(R)==len(I)==len(z['results'])==16,'all fixed keys');seen=set();F=collections.defaultdict(collections.Counter);tapes={};valid={}
 for x in z['results']:
  i,s,arm=x['index'],x['seat'],x['arm'];key=(i,s,arm);k=f'{i}-{s}-{arm}';y=I[k];need(key in R and key not in seen,'actual each registered game')
  seen.add(key);d=f['registration'].parent/k;actual=read(d/'result.json');need(all(actual[k]==v for k,v in x.items()),'actual result summary subset');x=actual;need(x['registration_sha']==h('registration') and x['source']==r['source'] and x['model_sha']==r['model_sha'] and x['map_sha']==maps[i]['map_sha'] and H((d/'tape.json').read_bytes())==x['tape_sha'] and H((d/'funnel.json').read_bytes())==x['funnel_sha'],'actual source and files');tape=read(d/'tape.json');q=read(d/'funnel.json');need(len(tape)==len(q)==y['roots'] and x['tick']==y['end_tick'] and x['terminal_sha']==y['terminal_sha']==q[-1]['after_sha'] and x['score']==y['score']==0 and x['shots'][s]==y['own_shots']==x['hits'][0]==0 and x['self_hits'][s]==0 and x['preinjury_windows']==0,'natural whole all loss, independent original C')
  need([sum(u['ms'][j]>100 for u in q) for j in (0,1)]==x['timeouts'] and x['valid']==y['valid']==(not any(x['timeouts'])),'actual deadlines');valid[key]=x['valid'];tapes[key]=tape
  if arm=='argmax':need((d/'tape.json').read_bytes()==(f['old'].parent/f'{i}-{s}-tape.json').read_bytes() and x['terminal_sha']==next(v['terminal_sha'] for v in old['facts'] if v['index']==i and v['seat']==s),'all8 control tapes exact old')
  F[arm].update(games=1,valid=int(x['valid']),lost=1,own_shots=x['shots'][s],own_hits=x['hits'][0],selfhit=x['self_hits'][s],prewindow=x['preinjury_windows'],all_roots=len(q),physical_frames=x['tick'])
  for v,u in zip(tape,q):
   l=u['policy'];ids=[j for j,b in enumerate(l['legal']) if b];lo=l['logits'];need(len(lo)==len(l['legal'])==37 and all((v is not None)==k for v,k in zip(lo,l['legal'])) and u['tick']==v[0] and l['actual_action']==u['action'] and u['action'] in ids,'true public legal selected action')
   best=max(ids,key=lo.__getitem__);mx=lo[best];w={j:math.exp(lo[j]-mx) for j in ids};prob=[w.get(j,0.)/sum(w.values()) for j in range(37)]
   need(best==l['argmax'] and max(abs(j-v) for j,v in zip(prob,l['probabilities']))<1e-12,'actual NN prior probability from recorded logits')
   if u['tick']<60:
    need(u['action']==best and l['u'] is None and l['sampled_action'] is None,'identical preparation argmax');F[arm]['prep']+=1
   else:
    val=int(H(enc([r['rng_domain'],x['map_sha'],maps[i]['seed'],s,u['tick']]))[:16],16)>>11;val/=2**53
    need(val==l['u'],'exact deterministic uniform variate');cum=0.;choice=ids[-1]
    for j,p in enumerate(prob):
     cum+=p
     if val<cum:choice=j;break
    need(choice==l['sampled_action'] and u['action']==(best if arm=='argmax' else choice),'fixed actual behavior')
    F[arm].update(battle=1,turns=int(turn(u['action'])),changed=int(u['action']!=best),preinjury_turn=int(turn(u['action']) and (x['first_damage'] is None or u['tick']<x['first_damage'])))
 need(len(seen)==16 and sum(v['all_roots'] for v in F.values())==a['total_decisions']==5378 and sum(v['physical_frames'] for v in F.values())==a['total_frames']==21483 and all(tapes[i,s,'argmax'][:15]==tapes[i,s,'prior100'][:15] for i in range(4) for s in (0,1)),'all fixed natural tapes and prep')
 need(F['argmax']['battle']==2611 and F['argmax']['turns']==0 and F['argmax']['valid']==6 and F['prior100']['battle']==2527 and F['prior100']['turns']==1284 and F['prior100']['changed']==1604 and F['prior100']['valid']==3 and sum(valid[i,s,'argmax'] and valid[i,s,'prior100'] for i in range(4) for s in (0,1))==a['matched_pairs']==1,'actual turning restored without winning')
 return dict(schema='katatank-r149-frozen-prior-paired-development-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(arms={k:dict(v) for k,v in F.items()},original_control_tapes_equal=8,matched_valid=1,new_wins=0),scope='16 real full natural already-seen ordinary maps vs same self-owned independent continuous raw response, same frozen student weight and safe V3; prep common argmax, battle argmax or explicitly applied original temperature scalar to masked NN priors, not MCTS. Whole 5378 decisions and 21483 physical frames independently replayed in original C. T1 changes turns and still no shot/hit/prewindow, all loss, 7 deadline-invalid. No fresh blind, Baby or official submission.',may_promote=False,open=[dict(id='PREINJURY_POLICY_ARGMAX',diagnosis='R149 changing only legal masked NN sampling restores1284/2527 turn decisions vs0/2611, and1604 selected actions differ from argmax. All16 natural full games still lose with zero own preinjury fire windows/shots/hits; strict6 vs3 losses, one paired valid. Correcting decode alone insufficient.',acceptance='Do not adopt pure randomization as improvement. Need physically reachable safe windows, actual useful search/target support for them and complete active normal raw-response wins before new held maps. Preserve original MCTS behavior provenance and hard own selfhit gate.')])
