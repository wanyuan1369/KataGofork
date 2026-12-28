"""Registered actual R80 pure-NN failures -> fixed pre-injury R79 continuation.
Training course only: no Baby, no holdout, no new weight update.
"""
from katatank.duel_r79_course import *
from katatank.policy_target_schema import INTEGRATED_SCHEMA,validate_targets
BASE90='804a853f4520e1c668af62c20d0a262ff141b8325af0d5b064a51d1dcb530623'
FP90='5a43cbf74f84cc00f0c58a15ecf9a111e583f9794f5ffa42ea22496e93957fe3'
PINS={'r80-capacity/eval/b4c32-trained/report.json':'19d967457c46d69cba05321120b4b0f92878583ef53609bde7e78977d9aae816','r80-capacity/eval/eval-registration.json':'ba31fcfb56fa5381346397d92cfc1cb3eb1f36da8001f7f994bf911dc395dfc0','r80-capacity/eval/test-maps.json':'515e12feecdb4130e33eafa5b673baf01b1e4cfb06daf500b73a357fa353995c','r80-capacity/b4c32/candidate.ckpt':BASE90}
def verify_pins(w):
 for k,v in PINS.items(): assert sha(w/k)==v,(k,'digest')
def seeds(i,s):return [901000+i*1000+s*100+k for k in range(3)]
def checkpoint(w):
 verify_pins(w)
 # Legacy historical checkpoint: no new R86 registry metadata and no schema conversion.
 cp=w/'r80-capacity/b4c32/candidate.ckpt';e=NetworkEvaluator(load_checkpoint(cp,expected_config='b4c32',expected_optimizer='SGD',expected_file_sha256=BASE90).model.eval());assert e.fingerprint==FP90;return e
def full_replay(w,r,seat,sourcefact,oracle,out=None):
 p=w/'r80-capacity/eval/b4c32-trained';t=p/f"{r['index']}-{seat}-tape.json";f=p/f"{r['index']}-{seat}-funnel.json"
 assert sha(t)==sourcefact['tape_sha'] and sha(f)==sourcefact['funnel_sha'] and sourcefact['valid'] and sourcefact['score']==0 and sourcefact['model_sha']==BASE90 and sourcefact['model_fingerprint']==FP90 and sourcefact['map']==r['map_sha']
 tape=read(t);funnel=read(f);assert len(tape)==len(funnel)
 first=min(x['tick'] for x in sourcefact['events'] if x['victim']==seat)
 target=max(60,4*((first-8)//4));a=initial(r);root=None;ev=[];first_hp=None
 for (tick,acts),ff in zip(tape,funnel):
  assert a.tick==tick==ff['tick'] and float(a.match.S.tanks[seat].hp)==ff['hp_before']
  if tick==target:root=a.clone()
  if tick>=60:assert acts[1-seat]==rival(*a.observation(1-seat)) and encode(a,seat)[2][ACTIONS.index(acts[seat])]
  ev+=oracle.step(a,acts);assert float(a.match.S.tanks[seat].hp)==ff['hp_after']
  if ff['hp_after']<ff['hp_before'] and first_hp is None:first_hp=tick
 assert a.terminal and native(a)==sourcefact['terminal'] and ev==sourcefact['events'] and first_hp==sourcefact['first_damage'] and first_hp<=first<first_hp+4 and root is not None
 raw,changes=root.native_state_bytes();pub=[root.observation(s) for s in (0,1)]
 info=dict(index=r['index'],seat=seat,map=r['map_sha'],root_tick=target,original_first_physical_injury=first,original_first_injury_decision=first_hp,root_sha=native(root),state_bytes_sha=H(raw),changes=list(changes),public_sha=H(jd(pub).encode()),prefix_sha=H(jd([x for x in tape if x[0]<target]).encode()),old_tape_sha=sha(t),old_funnel_sha=sha(f),old_terminal_sha=sourcefact['terminal'],hp=[int(root.match.S.tanks[s].hp) for s in range(2)],initial_fire_ids=np.flatnonzero(encode(root,seat)[2]&FIRE).tolist(),seeds=seeds(r['index'],seat))
 if out:
  d=out/f"root-{r['index']}-{seat}";d.mkdir(exist_ok=False);(d/'native.bin').write_bytes(raw);put(d/'public.json',pub);put(d/'source-tape.json',tape);put(d/'source-funnel.json',funnel);put(d/'root.json',info)
 return root,info
def register(w,out):
 verify_temp_sources();verify_pins(w);out.mkdir(exist_ok=False);src=identity();assert not src['dirty'] and FEATURE_SCHEMA=='katatank-public-subcell-v2' and src['fire_profile']=='locked-flight-2p-v3'
 maps=read(w/'r80-capacity/eval/test-maps.json');report=read(w/'r80-capacity/eval/b4c32-trained/report.json');old=read(w/'r80-capacity/eval/eval-registration.json')
 assert len(report['facts'])==16 and len(maps)==8 and report['registration_sha']==PINS['r80-capacity/eval/eval-registration.json']
 facts=[]
 with tempfile.TemporaryDirectory() as t:
  oracle=Oracle(t)
  for r in maps:
   r['map_sha']=r['map_sha256'];assert geom(r['map'])==r['map_sha']
   for s in (0,1):
    sf=next(x for x in report['facts'] if x['index']==r['index'] and x['seat']==s);_,q=full_replay(w,r,s,sf,oracle,out);facts.append(q)
 assert len(facts)==16 and len({(x['index'],x['seat']) for x in facts})==16
 put(out/'registration.json',dict(source=src,source_pins=PINS,checkpoint_sha=BASE90,model_fingerprint=FP90,baby_role='not_present',model_source='own historical original KataGo V15 B4 R80 checkpoint (legacy scope, external SHA), no Baby implementation/weights/action supervision/parameters',maps=maps,roots=facts,modes=list(MODES),budget=BUDGET,depth=DEPTH,root_prior=dict(temperature=1.1,noise=True,concentration=10.83,mix=.25),guide=dict(post_noise_mix=MIXES,width=WIDTH,depth=HORIZON,cap=CAP),behavior_temp=dict(early=.75,late=.15,halflife=19,source=TEMP_SOURCES),root_rule='all16 old R80 losses; exact original C first own projectile damage physical tick minus8 aligned down4, clipped to60, full known tape replay. Retrospective offline curriculum, no deployment access to future.',course=dict(max_decisions=FULL_LIMIT,stop='natural terminal or capped; all32, no terminal TD for caps'),scope='old development geometry, actual own-network failure-state distribution, new actual conditional one-seat MCTS continuation PVT. No independent new test, no Baby, no weight training; offline >100ms retained as teacher research only. Original referee source verified.'))
 print('R90_REGISTER',[(x['index'],x['seat'],x['root_tick'],x['original_first_physical_injury'],x['hp']) for x in facts],flush=True)
def root_for(w,out,r,seat,oracle):
 reg=read(out/'registration.json');report=read(w/'r80-capacity/eval/b4c32-trained/report.json');sf=next(x for x in report['facts'] if x['index']==r['index'] and x['seat']==seat);a,q=full_replay(w,r,seat,sf,oracle)
 expected=next(x for x in reg['roots'] if x['index']==r['index'] and x['seat']==seat)
 d=out/f"root-{r['index']}-{seat}";assert q==expected==read(d/'root.json') and sha(d/'native.bin')==q['state_bytes_sha'] and H(jd(read(d/'public.json')).encode())==q['public_sha'];return a
def run90(w,out,index):
 verify_temp_sources();torch.set_num_threads(1);torch.set_num_interop_threads(1);reg=read(out/'registration.json');assert identity()==reg['source'];r=reg['maps'][index];e=checkpoint(w)
 with tempfile.TemporaryDirectory() as tmp:
  d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior');orc=Oracle(d);tdlib=build_td(d/'td')
  for seat in (0,1):
   ar=root_for(w,out,r,seat,orc)
   for mode in MODES:
    stat=game(ar,seat,e,g,libs,lib,orc,tdlib,mode,'full',seeds(index,seat),out/f'full-{index}-{seat}-{mode}')
    print('R90_ARM',index,seat,mode,stat['points'],stat['emitted'],len(stat['hits']),len(stat['self_hits']),stat['stop'],stat['over100'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=('register','run','aggregate'),required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--index',type=int);a=p.parse_args()
 if a.phase=='register':register(a.workspace,a.out)
 elif a.phase=='run':run90(a.workspace,a.out,a.index)
 else:aggregate(a.out,'full',8)
