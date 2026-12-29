"""Actual pair-matched original-loss training with explicit peer terminal V only."""
import collections,math,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_r175_receipt import jl
SCHEMA='katatank-r167-real-bilateral-terminal-v-fit-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R167ActualBothSeatTerminalVFit' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 reg=read(f['registration']);a=read(f['authorization']);z=read(f['summary']);b=read(f['independent']);ne=read(f['extract_negative']);nf=read(f['fit_negative'])
 need(not reg['source']['dirty'] and not a['source']['dirty'] and a['source']==z['source']==b['source']==nf['source'] and reg['source']['referee_archive']==a['source']['referee_archive'] and reg['source']['referee_c']==a['source']['referee_c'] and a['extract_registration']==z['extract_registration']==b['registration_sha']==h('registration') and z['authorization']==b['authorization_sha']==h('authorization') and a['approved'] and a['parent']==reg['parent']==h('parent') and a['r160_independent']==reg['r160_independent']==h('r160_audit') and a['r166_independent']==h('r166_audit') and reg['r160_registration']==h('r160_reg') and reg['r166_registration']==h('r166_reg') and nf['optimizer_steps']==ne['actual_optimizer_steps']==0,'both actual source stages and independent real natural course authorization')
 need(len(ne['fields'])==14 and len(nf['facts'])==24 and all(x['loss_calls']==x['optimizer_calls']==0 and x['state_unchanged'] and x['error'] for x in nf['facts']) and b['negative_record_counts']==[14,24] and z['negative_sha']==h('fit_negative'),'recorded genuine input/optimizer negative controls, no optimizer side effect')
 N=0;files=0;K=set();vals=collections.Counter();P={};sources={160:f['r160_reg'].parent,166:f['r166_reg'].parent}
 for key,x in reg['manifest'].items():
  n=x['roots'];hero=x['hero'];sid=x['source'];need(key==f"{sid}-{x['key']:02d}" and sid in sources and hero in (0,1),'exact source key and hero');d=next(sources[sid].glob(f"{x['key']:02d}-*"));end=read(d/'natural-terminal.json');peer=f['registration'].parent/(key+'-peer.npz')
  need(x['peer_sha']==H(peer.read_bytes()) and x['points']==end['points'] and n==end['roots']==len(reg['rows'][key]),'genuine both-perspective terminal points and full roots')
  for k,v in x['files'].items():need(H((d/k).read_bytes())==v,'changed original real course constituent');files+=1
  with zipfile.ZipFile(peer) as pkg:need(set(pkg.namelist())=={s+'.npy' for s in ('spatial','global_input','legal','cell','prep','points','seat','tick','root_sha','public_sha','terminal_sha','source_key','lineage')},'peer never has policy, TD or action labels')
  points=numeric(peer,'points',(n,),'<f8','d');seats=numeric(peer,'seat',(n,),'<i8','q');ticks=numeric(peer,'tick',(n,),'<i8','q')
  for j,r in enumerate(reg['rows'][key]):
   need(j<n and len(r['hero'])==len(r['peer'])==64 and r['hero']!=r['peer'] and points[j]==end['points'][1-hero] and seats[j]==1-hero and ticks[j]==read(d/(str(j)+'.json'))['tick'],'actual raw public peer and terminal truth, no invented TD')
   K.add((key,j));vals.update({sid:1});P[(key,j)]=(end['points'][hero],end['points'][1-hero])
  N+=n
 need(N==len(K)==z['roots']==b['roots']==1369 and vals=={160:1342,166:27} and files==b['file_count']==2826 and len(reg['manifest'])==22,'all 22 sources/1369 actual roots independently replayed two-seat public features')
 refs=collections.Counter(tuple(k) for row in reg['order'] for k in row)
 need(len(reg['order'])==reg['steps']==a['steps']==b['steps']==z['steps_per_arm']==696 and all(len(x)==4 for x in reg['order']) and sum(refs.values())==b['root_exposures']==2784 and set(refs)==K and collections.Counter(refs.values())=={2:1323,3:46},'equal fixed sample order, padding count not extra games')
 F={};first={}
 for mode in ('hero-v','peer-v'):
  r=read(f[mode+'_report']);logs=jl(f[mode+'_steps']);q=z['arms'][mode];v=b['arms'][mode]
  need(r['authorization_sha']==h('authorization') and r['source']==a['source'] and r['mode']==mode and q['report_sha']==h(mode+'_report') and r['steps_sha']==q['steps_sha']==h(mode+'_steps') and len(logs)==r['steps']==696 and r['samples']==reg['samples']==z['samples_per_arm']==5568,'actual original optimizer and exact fixed sample stream')
  E=[];clips=0
  for t,(e,order) in enumerate(zip(logs,reg['order'])):
   y=e['metrics'];need(e['refs']==order and e['step']==t and (y['p_rows'],y['v_rows'],y['td_rows'])==(4,8,4) and y['samples']==(t+1)*8 and y['lookahead_counter']==(t+1)%6 and all(math.isfinite(g) and g>=0 for g in e['grad_norms'].values() if g is not None),'true loss denominator, no peer P/TD')
   expected=.93*y['policy_loss_sum']+.6*(y['hero_value_loss_sum']+y['extra_value_loss_sum'])+.6*y['td_loss_sum'];E.append(abs(expected-y['loss_sum']));clips+=y['research_preclip_norm']>y['research_clip_cap']
  need(max(E)<3e-6 and math.isclose(max(E),q['max_loss_error'],abs_tol=1e-10) and math.isclose(max(E),v['max_error'],abs_tol=1e-10) and clips==v['actual_clip']==0 and q['first']==logs[0]['metrics'] and q['last']==logs[-1]['metrics'],'actual original loss math independent rederivation')
  for step,w,snap,ind in zip((348,696),r['snapshots'],q['snapshots'],v['snapshots']):
   need(w==snap==read(f[f'{mode}_{step}_meta']) and all(ind[k]==v0 for k,v0 in snap.items()) and snap['step']==step and snap['swa_n']==step//12 and snap['sha']==h(f'{mode}_{step}') and ind['changed']==ind['momentum_slots']==35,'actual reloaded checkpoint and independent tensors/optimizer/SWA proof')
  F[mode]=dict(samples=5568,p_rows=2784,terminal_v_rows=5568,td_rows=2784,checkpoint=q['snapshots'][-1],maximum_loss_math_error=max(E));first[mode]=q['first']
 need(first['hero-v']['policy_loss_sum']==first['peer-v']['policy_loss_sum'] and first['hero-v']['hero_value_loss_sum']==first['peer-v']['hero_value_loss_sum'] and first['hero-v']['td_loss_sum']==first['peer-v']['td_loss_sum'] and first['hero-v']['extra_value_loss_sum']==first['hero-v']['hero_value_loss_sum'] and first['peer-v']['extra_value_loss_sum']!=first['hero-v']['extra_value_loss_sum'] and F['hero-v']['checkpoint']['sha']!=F['peer-v']['checkpoint']['sha'],'controlled extra V-only perspective difference')
 return dict(schema='katatank-r167-real-bilateral-terminal-v-fit-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(archives=22,actual_roots=1369,actual_source_files=files,paired_root_exposures=2784,actual_steps_per_arm=696,arms=F,peer_policy_and_td_rows=0,peer_actions_supervised=0,negative_controls=38),scope='Independent replay of all1369 true roots and both public viewpoints, all 22 natural original own raw courses and correlated R166 suffixes. Two fixed equal-dose original P/V/TD optimizations starting same grid97 checkpoint, per batch four genuine hero P and TD labels, eight true terminal V. Only extra terminal-V perspective differs. Peer has no policy/TD/action labels. Four actual reloaded checkpoint tensor/optimizer/SWA fingerprints independently calculated. Not a new strength game, no model promotion or Baby imitation.',may_promote=False,open=[dict(id='STATE_CONDITIONED_POLICY_FEATURES',diagnosis='Actual both-seat terminal V-only supplement is now trainable with equal-dose same genuine PVT roots and fixed original losses, but 1369 roots include only one original active course and six related continuations; model strength untested.',acceptance='Freeze all three models and opt-in exact speed-only evaluator before independent new ordinary map unsealing. Complete all fixed48 same-map seat-paired actual games, strict timings, safety and active hit/win metrics and independent raw referee tape replays. Report old frozen25 value contrasts separately, no new winning strength claim unless actual games show it.')])
