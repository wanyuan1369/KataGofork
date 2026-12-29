"""Necessary geometry rank failure and actual native seen-development diagnosis."""
import ast,collections,json,math,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r191-rank-r192-prefire-actual-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R191RankR192ActualPrefireDiagnosis' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r,s,a,b,old=(read(f[k]) for k in ('rank_reg','rank_summary','rank_audit','old_reach_audit','old_reach_reg'))
 need(r['r188_registration_sha']==h('old_reach_reg') and r['r188_audit_sha']==s['baseline_audit_sha']==h('old_reach_audit') and s['registration_sha']==a['registration_sha']==h('rank_reg') and s['audit_sha']==h('rank_audit') and r['script_sha']==h('rank_src') and r['source']==a['source'] and not r['source']['dirty'],'exact original finite root contrast')
 need(r['roots']==old['roots'] and r['thresholds']==old['thresholds']==[288,178,112] and r['budget_per_game_arm']==old['budget_per_game_arm']==3000 and r['depths']==old['depths']==[3,8] and len(a['facts'])==len(b['facts'])==8,'same registered root references, depth, legal budget')
 counts=collections.Counter();reasons=collections.defaultdict(collections.Counter);rank=collections.Counter();gaps=[];unique=set();ou=set();layers=changed=0
 with zipfile.ZipFile(f['rank_archive']) as z,zipfile.ZipFile(f['old_reach_archive']) as base:
  pre='r191-necessary-rank/';bp='r188-threshold/'
  need(H(z.read(pre+'registration.json'))==h('rank_reg') and H(z.read(pre+'summary.json'))==h('rank_summary') and H(z.read(pre+'audit.json'))==h('rank_audit'),'actual all8 archive')
  for w,v in zip(a['facts'],b['facts']):
   k=w['key'];mode=w['mode'];need(k==v['key'] and mode==v['mode'] and len(w['subgroups'])==len(v['subgroups']),'complete same old scopes')
   for t,u in zip(w['subgroups'],v['subgroups']):
    need(t['tick']==u['tick'] and t['depth']==u['depth'],'same exact historical roots')
    path=f"{k}-{mode}/{t['tick']}-{t['depth']}.jsonl";raw=z.read(pre+path);raw0=base.read(bp+path)
    need(H(raw)==t['trace_sha'] and H(raw0)==u['trace_sha'],'actual raw traces old and new')
    x=[json.loads(l) for l in raw.splitlines()];y=[json.loads(l) for l in raw0.splitlines()]
    parents=[q for q in x if q['kind']=='parent'];edges=[q for q in x if q['kind']=='nonfire'];ranks=[q for q in x if q['kind']=='rank'];xr=[q['paths'] for q in x if q['kind']=='retained'];yr=[q['paths'] for q in y if q['kind']=='retained']
    need(len(parents)==len(t['parents']) and len(edges)==t['used'] and len(xr)==len(yr) and len(ranks)==sum(q['status']=='eligible' for q in edges),'actual finite nonfire and eligible-score counts')
    layers+=len(xr);changed+=sum(a0!=b0 for a0,b0 in zip(xr,yr))
    for q,p in zip(parents,t['parents']):
     need(q['state']==p['native'] and q['path']==p['path'] and not q['short_fire'] and not q['v3_fire'] and sum(p['short_reasons'].values())==45 and not p['legal_fire'],'original independent 45 booleans no actual opening')
     unique.add(p['native']);reasons[mode].update(p['short_reasons'])
    ou.update(q['native'] for q in u['parents'])
    for q in ranks:
     v0=q['detail'];rank[v0['kind']]+=1
     if v0['kind']=='first_release_margin':gaps.append(v0['gap'])
    counts.update(parents=len(parents),branches=len(edges),own_injury=sum(q['branch']['own_damaged'] for q in edges),child_self_hit=sum(q['branch']['own_self_hit'] for q in edges),fire_pairs=0,windows=0,short_windows=0,fire_hits=0,fire_clean_hit=0)
 need(dict(counts)==s['counts']==s['baseline_counts']==a['counts']==b['counts'] and counts['branches']==8460 and counts['parents']==216 and counts['own_injury']==828 and dict(rank)==s['rank_counts']=={'range':6230,'first_release_margin':1402} and min(gaps)==s['best_delta'] and all(g>0 for g in gaps) and s['nonpositive_delta']==0 and layers==s['retained_layers']==118 and changed==s['changed_retained_layers']==60 and len(unique)==len(ou)==52 and len(unique&ou)==s['shared']==32 and len(unique-ou)==s['new_unique']==20 and {k:dict(v) for k,v in reasons.items()}==s['short_first_reasons'],'changed ranks still no safe window or hit; necessary deficits positive')
 dr,ds,ag,di,na=(read(f[k]) for k in ('diag_reg','diag_report','diag_aggregate','diag_independent','native_independent'))
 need(dr['audited_source']==ds['source']['audited_source']==di['source']==na['source'] and dr['audit_sha']==h('native_independent') and dr['registration_sha']==na['registration_sha']==h('native_reg') and dr['maps_sha']==na['maps_sha']==h('native_maps') and dr['model']==na['model'] and dr['diagnostic_script_sha']==h('diag_src'),'exact seen native traces, original frozen model/physics')
 wrapper=[ast.literal_eval(n.value) for n in ast.parse(f['diag_src'].read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='motion' for t in n.targets)]
 need(len(wrapper)==1 and isinstance(wrapper[0],str) and H(wrapper[0].encode())==dr['motion_wrapper_sha'] and f['motion_src'].read_bytes().endswith(b'\n'+wrapper[0].encode()) and H(f['motion_src'].read_bytes()[:-len(wrapper[0].encode())-1])==di['source']['referee_c'],'exact actual original referee plus registered motion witness source')
 need(ds['registration_sha']==di['registration_sha']==h('diag_reg') and di['report_sha']==ag['report_sha']==h('diag_report') and di['aggregate_sha']==h('diag_aggregate') and di['archive_sha']==h('diag_archive') and len(ds['facts'])==len(di['facts'])==len(na['facts'])==len(dr['keys'])==16,'complete all15+1 seen diagnostic, no selective roots')
 C=collections.Counter();short=collections.Counter();long=collections.Counter();acts=collections.Counter();types=collections.Counter();mass=[];deltas=[]
 Fire=set(range(8,97,2)); need(len(Fire)==45,'fixed grid97')
 with zipfile.ZipFile(f['diag_archive']) as z,zipfile.ZipFile(f['native_archive']) as zz:
  pre='r192-native-prefire/';p0='r191-native-eval-v2/'
  need(H(z.read(pre+'registration.json'))==h('diag_reg') and H(z.read(pre+'report.json'))==h('diag_report') and H(z.read(pre+'aggregate.json'))==h('diag_aggregate'),'actual full diagnostic archive')
  for rr,d,i,n in zip(dr['keys'],ds['facts'],di['facts'],na['facts']):
   k=rr['key'];seat=n['hero'];need(k==d['key']==i['key']==n['key'] and rr['result_sha']==n['result_sha'] and rr['trace_sha']==d['trace_sha']==i['trace_sha']==n['trace_sha'] and rr['first_damage']==d['first_damage']==i['first_damage']==n['first_damage'],'fixed original actual full or invalid key')
   tr=zz.read(p0+k+'/trace.jsonl');raw=z.read(pre+k+'.jsonl')
   need(H(tr)==rr['trace_sha'] and H(raw)==d['diagnostic_sha']==i['diagnostic_sha'],'all rows exact native/diagnostic')
   y=[json.loads(x) for x in tr.splitlines()];rows=[json.loads(x) for x in raw.splitlines()];X={q['tick']:q for q in y};b0=[q for q in rows if q['tick']>=60];need(b0[-1]['tick']==(rr['first_damage'] if rr['first_damage'] is not None else n['tick']) and all(q['tick']<=b0[-1]['tick'] for q in rows),'first true battle injury included, un-applied timeout retained')
   types[b0[0]['own_type']]+=1
   for q in rows:
    x=X[q['tick']];need(q['public_sha']==x['public_sha'][seat] and q['actual_action']==x['actions'][seat] and q['argmax']==x['own']['index'] and q['legal']==x['own']['legal'] and q['applied']==x['applied'],'actual archived public state/own behavior only')
    if q['tick']<60:need(not q['motion'],'preparation not counted as battle movement');continue
    C.update(roots=1,applied=int(q['applied']),within112=int(q['distance']<=112),own_move_nonzero=int(bool(q['actual_action']['move'])),own_turn_nonzero=int(bool(q['actual_action']['turn'])))
    lo=q['unmasked_logits'];need(len(lo)==97 and all(math.isfinite(v) for v in lo) and q['raw_battle_argmax']==max(range(7,97),key=lambda n:lo[n]) and q['raw_battle_fire']==(q['raw_battle_argmax'] in Fire),'actual unmasked battle rank, not inferred shooting desire')
    w=[math.exp(v-max(lo[7:])) for v in lo[7:]];fm=sum(w[i-7] for i in Fire)/sum(w);need(abs(fm-q['raw_battle_fire_mass'])<2e-7,'original unmasked fire mass')
    C['raw_fire_argmax']+=q['raw_battle_fire'];mass.append(q['raw_battle_fire_mass']);acts[q['argmax']]+=1
    need(sum(q['legal'])==45 and len(q['short_reasons'])==45 and not q['short_pass'] and not q['legal_fire'] and not q['long']['actual'][0] and not q['actual_action']['fire'] and q['own_shells']==0,'actual legal mask nonfire and all short/long failed')
    short.update(q['short_reasons']);long[q['long']['reason']]+=1
    if q['distance']<=112:
     need(q['raw_battle_fire'],'every actual near root raw fire preference')
     if q['necessary']['kind']=='first_release_margin':C['margin_computed']+=1;deltas.append(q['necessary']['gap'])
    else:need(set(q['short_reasons'])=={'short_range_gt112'},'exact first range rejection across45')
    for v in q.get('motion',[]):
     p1=v['positions'][seat];p2=v['positions'][1-seat];dx=p1[2]-p1[0];dy=p1[3]-p1[1];norm=math.hypot(dx,dy);need(norm>0,'actual nonzero commanded movement')
     along=((p1[6]-p1[0])*dx+(p1[7]-p1[1])*dy)/norm;wall=((p1[4]-p1[0])*dx+(p1[5]-p1[1])*dy)/norm;actual=math.dist(p1[:2],p1[6:8])
     C.update(intended_path_length=norm,actual_path_length=actual,wall_removed_along_command=norm-wall,push_removed_along_command=wall-along,near_zero_real_motion_frames=int(actual<=1e-8),motion_frames=1,own_wall_projection_frames=int(math.dist(p1[2:4],p1[4:6])>1e-8),enemy_wall_frames=int(math.dist(p2[2:4],p2[4:6])>1e-8),own_push_frames=int(math.dist(p1[4:6],p1[6:8])>1e-8))
 need(set(C)==set(di['counts']) and all(math.isclose(v,di['counts'][k],abs_tol=1e-8,rel_tol=1e-9) for k,v in C.items()) and dict(short)==di['short_reasons']==ds['short_reasons'] and dict(long)==di['long_reasons']==ds['long_reasons'] and len(deltas)==31 and min(deltas)>0 and C['roots']==2997 and C['applied']==2996 and C['own_wall_projection_frames']==8580 and C['motion_frames']==11984 and C['raw_fire_argmax']==1738 and C['within112']==56 and C['own_push_frames']==0 and di['fresh_NN_samples']==122 and di['near_geom_all']==56 and types=={'cruiser':16},'actual independent physical wall loss and unmasked policy facts; no causal win claim')
 return dict(schema='katatank-r191-rank-r192-prefire-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(rank_edges=8460,rank_changed_retained_layers=60,rank_actual_new_unique_parents=20,rank_fire_windows=0,rank_positive_necessary_gaps=1402,rank_min_gap=min(gaps),actual_seen_prefire=dict(C),actual_short_first_reasons=dict(short),actual_long_first_reasons=dict(long),independent_reinferences=122,actual_near_recomputed=56,actual_close_margin_min=min(deltas),actual_close_margin_max=max(deltas)),scope='R191-necessary-rank eight fixed finite historical scopes, same original safety rules/physical response, independent all retained parents/9720 short checks; no window/hit, 60/118 retained paths changed, not strength, no natural. R192 only already-seen R19116 traces (15 valid natural failures and 1 failed own timeout): actual original-C frame projection/push and archived own observations, all 2997 pre-injury roots including unapplied final one, independently recomputed all56 near short/long and actual own NN122 (not all forward), full saved unmasked ranks. No Baby reexecution/copied labels/future-action input, no new decisions or training; actual movement loss is not causal proof of all losses.',may_promote=False,open=[dict(id='COURSE_REACH_BEFORE_INJURY',diagnosis='Fixed necessary-margin rank changes 60/118 layers but no safe windows; real seen-native diagnosis wall-corrected8580/11984 frames, 1738 raw fire tops but all2997 masks no fire; near56 all raw fire prefer yet exact short/long fail. All own cooldown/shells zero. Need separate causal movement improvement.',acceptance='R193 new authored wide/narrow wall courses, independent geometry/true original C four-frame projection fixture; only public wall projection route prior, original neural/mask/fire/old dynamic own opponent/seed and budget fixed. Record actual safe windows/real emit and hit/first injury/own self and all strict timing. Mere closer distance/fewer wall corrections not promotion. Full natural only with actual new proof and hit.')])
