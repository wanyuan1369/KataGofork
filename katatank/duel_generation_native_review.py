"""Ordinary parent/offspring gate with immutable ledger and fresh native replay.
Pure-stdlib receipt validation; heavy replay is separate, not run by the planner.
Never executes the opponent, optimizes an actor, advances queue or opens blind maps.
"""
import argparse,collections,json,re
from pathlib import Path
from katatank.duel_course_review import H,inside,need,read
from katatank.duel_generation_comparison import compare
SCHEMA='katatank-native-generation-observation-v1'
ROUND_BOOK=Path(__file__).resolve().parent/'rounds'
def rosterkey(z):return (z['map_sha256'],z['setup_sha256'],z['seed'],z['seat'])
def rows(p):return [json.loads(v) for v in p.read_bytes().splitlines()]
def terminal(root,folder,maps):
 from katatank.duel_2p_train import load_maps,new_arena
 from katatank.duel_provenance import setup_id
 mp=dict(load_maps(maps));out={}
 for arm in ('parent','offspring'):
  values=[]
  for z in rows(folder/(arm+'.jsonl')):
   if z['invalid']:continue
   g,setup,seed,seat=rosterkey(z);r=mp[g];need(setup==setup_id(r) and seed==r['seed'],'wrong initial setup');a=new_arena(r)
   p=folder/(arm+'.jsonl.tapes')/(g+'-'+str(seat)+'.json');t=read(p);need(H(p.read_bytes())==z['tape_file_sha256'],'tape changed')
   for tick,acts in t:
    need(tick==a.tick and not a.terminal,'nonchronological game tape');a.advance(acts)
   state,extra=a.native_state_bytes();fp=H(state+bytes(extra));scores=a.scores()[0];pts=[scores[i] for i in (0,1)];outcome={0:'loss',50:'draw',100:'win'}[pts[seat]]
   need(a.terminal and a.tick==z['tick'] and pts==z['scores'] and fp==z['terminal_state_sha256'] and outcome==z['outcome'],'does not replay to original end')
   values.append(dict(key=list(rosterkey(z)),tick=a.tick,score=pts,terminal_sha256=fp,real_outcome=outcome,raw_tape_sha256=z['tape_file_sha256']))
  out[arm]=values
 return out
def checkterm(s,replayed):
 good=[z for z in s if z['invalid'] is None];need(len(good)==len(replayed),'missing a valid replay')
 for z,r in zip(good,replayed):
  need(r==dict(key=list(rosterkey(z)),tick=z['tick'],score=z['scores'],terminal_sha256=z['terminal_state_sha256'],real_outcome=z['outcome'],raw_tape_sha256=z['tape_file_sha256']),'replay conclusion changed')
  need(z['scores'][z['seat']]=={'loss':0,'draw':50,'win':100}[r['real_outcome']],'stated result disagrees with terminal score')
 return len(good)
def issues(comp):
 out=[]
 def add(i,d,a):out.append(dict(id=i,diagnosis=d,acceptance=a))
 arms=comp['arms'];bad=[v for arm in arms.values() for v in arm['all_invalid']]
 first=[z for z in bad if z.get('reason')=='deadline' and z.get('seat')==z['hero_seat'] and z['tick']==60]
 rest=[z for z in bad if z.get('reason')=='deadline' and z.get('seat')==z['hero_seat'] and z['tick']>60]
 if first:add('FIRST_COMBAT_DEADLINE',f'{len(first)} first-combat calls exceeded the 100 ms hard limit in ordinary native matches; worst {max(v["ms"] for v in first):.2f} ms.','Keep original invalid games. Revalidate exact runtime, cold import separately and live first-turn end-to-end <=100ms on both seats; provenance for setup budget, compilation and resource limits.')
 if rest:add('STEADY_COMBAT_DEADLINE',f'{len(rest)} later own decisions exceeded 100 ms.','Recheck actual worst affected public observations, keep all processing and IPC included, preserve load configuration, then actually repeat the full normal roster. Never substitute a serial rerun for an invalid.')
 n=comp['arms_compact']['offspring']['win'];pr=comp['arms_compact']['parent']['win']
 if not n or n<=pr:add('ORDINARY_GENERATION_TRANSFER',f'Parent and offspring registered wins {pr} and {n}; shared valid pairs {comp["shared_valid"]}.','Prospective frozen candidate must create actual active advantage across both seats and multiple normal maps vs the unmodified native opponent, with all starts/timeouts listed. Training and heldout must stay disjoint.')
 if any(z['guard_evidence']['eligible_decisions']<=2 for z in arms.values()):add('ORDINARY_WINDOW_CREATION','Both checked generations rarely reached a certified usable game action window; do not infer a universal abstention or a firing defect from just zero wins.','Measure certified opportunities, actual emitted/hit projectiles and safety on matched starts; use independent own practice maps and responsive opponents for teacher updates, never train on these evaluation tapes.')
 if not out:add('INDEPENDENT_BLIND_REVIEW','This observation alone cannot authorize automatic promotion even with clean development outcomes.','Have an independent authority run untouched blind opponents/maps with exact resources; retain self-damage and timing gates.')
 return out
def ran(root,manifest,parent):
 m=read(manifest);need(m['schema']==SCHEMA and re.fullmatch(r'[A-Za-z0-9-]{1,50}',m['id']) and m['parent_receipt_sha256']==parent,'bad schema/id/parent')
 need(re.fullmatch('R[1-9][0-9]*',m['published_round']),'invalid round');book=ROUND_BOOK/(m['published_round']+'.json');need(H(book.read_bytes())==m['round_sha256'],'wrong public receipt');doc=read(book);need(doc['private_queue']['old_receipt']==parent and doc['release']=='BLOCKED','not same unpromoted parent')
 refs=m['artifacts'];paths={k:inside(root,v['file']) for k,v in refs.items()}
 for k,p in paths.items():
  h=H(p.read_bytes());need(h==refs[k]['sha256'],'changed evidence '+k)
  if k!='replay':need(doc['evidence_sha256'].get(refs[k]['file'])==h,'artifact does not match published round '+k)
 reg=read(paths['registration']);generation=read(paths['generation']);b=paths['registration'].parent
 need(reg['weights']['parent']==H(paths['parent_weight'].read_bytes())==generation['pre']['teacher_sha'] and reg['weights']['offspring']==H(paths['offspring_weight'].read_bytes())==generation['checkpoint_sha'] and reg['training_report_sha']==H(paths['generation'].read_bytes()),'different weights or generation')
 need(not reg['source']['dirty'] and reg['weights']['parent']!=reg['weights']['offspring'] and generation['after']['samples']>generation['before']['samples'] and reg['map_sha']==H(paths['maps'].read_bytes()),'no real update or maps differ')
 counts={};rep=read(paths['replay']);wanted={'registration','generation','parent_weight','offspring_weight','maps','replay','summary'}
 for arm in ('parent','offspring'):
  log=arm+'_log';ver=arm+'_verdict';wanted.update((log,ver));need(paths[log]==b/(arm+'.jsonl') and paths[ver]==b/(arm+'-verdict.json'),'unexpected file');z=rows(paths[log]);counts[arm]=checkterm(z,rep[arm])
  for row in z:
   if row['invalid']:continue
   name=arm+'-'+row['map_sha256']+'-'+str(row['seat']);wanted.add(name);need(paths[name]==b/(arm+'.jsonl.tapes')/(row['map_sha256']+'-'+str(row['seat'])+'.json'),'unbound game')
 need(set(paths)==wanted,'unrecognized or missing inputs');comp=compare(b);need(comp==read(paths['summary'])==doc['ordinary_native'] and all(counts[k]==v['valid'] for k,v in comp['arms'].items()),'summaries not attributable to that run')
 return dict(schema='katatank-native-generation-observation-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),scope='Registered offline ordinary 2P development with exact native opponent; limited runtime, no official, blind or mathematical all-win evidence.',facts=dict(results=comp['arms_compact'],shared_valid=comp['shared_valid'],paired_outcomes=comp['paired_outcomes'],native_terminal_replayed=counts,arm_diagnostics=comp['arms'],source=reg['source'],starts_per_arm=len(reg['keys']),frozen_round=m['published_round']),open=issues(comp),may_promote=False)
def run(root,manifest,parent):return ran(Path(root).resolve(),Path(manifest).resolve(),parent)
def build(root,replayfile,out):
 root=Path(root).resolve();folder=root/'r64-original-spawn-pair';book=ROUND_BOOK/'R64.json';r=read(book);maps=root/'private-fixtures/extra-dev-maps.json';paths=dict(registration=folder/'registration.json',summary=folder/'conclusion.json',generation=root/'r64-generation/report.json',parent_weight=root/'dynamic-latency-trained-own-plus-latency/candidate.ckpt',offspring_weight=root/'r64-generation/continued.ckpt',maps=maps,replay=replayfile)
 for arm in ('parent','offspring'):
  p=folder/(arm+'.jsonl');paths[arm+'_log']=p;paths[arm+'_verdict']=folder/(arm+'-verdict.json')
  for z in rows(p):
   if not z['invalid']:
    key=z['map_sha256']+'-'+str(z['seat']);paths[arm+'-'+key]=folder/(arm+'.jsonl.tapes')/(key+'.json')
 need(not out.exists() and not replayfile.exists(),'refuse overwriting historical evidence')
 replayfile.write_text(json.dumps(terminal(root,folder,maps),indent=2)+'\n');m=dict(schema=SCHEMA,id='OriginalNativeGeneration1',published_round='R64',round_sha256=H(book.read_bytes()),parent_receipt_sha256=r['private_queue']['old_receipt'],artifacts={k:dict(file=p.relative_to(root).as_posix(),sha256=H(p.read_bytes())) for k,p in paths.items()});out.write_text(json.dumps(m,indent=2)+'\n');run(root,out,m['parent_receipt_sha256'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--replay',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);a=p.parse_args();build(a.workspace,a.replay.resolve(),a.manifest.resolve())
