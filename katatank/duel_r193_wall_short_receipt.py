"""True 16 finite wall-prior matched courses. Wall correction is not strength."""
import collections,json,math,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r193-actual-public-wall-short-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R193ActualPublicWallShortContrast' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r,a,s,i,g=(read(f[k]) for k in ('reg','auth','summary','independent','geometry'))
 need(r['source']==i['source']==g['source'] and not r['source']['dirty'] and s['registration_sha']==i['registration_sha']==g['registration_sha']==a['registration_sha']==h('reg') and s['authorization_sha']==h('auth') and s['independent_sha']==a['independent_sha']==i['geometry_sha']==h('geometry') and i['summary_sha']==h('summary') and i['archive_sha']==h('archive') and a['approved'] and g['approved_geometry'] and r['script_sha']==g['producer_script_sha']==h('study_src') and r['maps_sha']==g['maps_sha']==h('maps') and r['fixtures_sha']==g['fixtures_sha']==h('fixtures'),'exact pre-approved independent geometry and source')
 need(r['r192_report_sha']==h('prefire_report') and r['r192_aggregate_sha']==h('prefire_aggregate') and r['model']['sha']==h('model') and r['horizon']==128 and g['exact_maps']==4 and g['layout_D4_groups']==[[0,1],[2,3]] and g['topology_D4_groups']==[[0,1,2,3]] and g['fixture_actions']==360 and g['positive_fire_fixtures']==4 and g['max_frame_error']==0 and len(r['keys'])==len(i['facts'])==len(s['facts'])==16 and not s['gate_pass'],'true controlled short course, only2 layout classes and1 topology, original exact flame positive fixture not battle')
 A=collections.defaultdict(collections.Counter);seen=set();seq={};change=[]
 with zipfile.ZipFile(f['archive']) as z:
  pre='r193-wall-short/'
  need(H(z.read(pre+'registration.json'))==h('reg') and H(z.read(pre+'authorization.json'))==h('auth') and H(z.read(pre+'summary.json'))==h('summary'),'actual all16 archive')
  for key,d in zip(r['keys'],i['facts']):
   seat=key['seat'];arm=key['arm'];k=f"{key['index']}-{seat}-{arm}";need(k==d['key'] and k not in seen,'fixed all axes');seen.add(k)
   raw=z.read(pre+k+'/trace.jsonl');rb=z.read(pre+k+'/report.json');q=json.loads(rb);sf=s['facts'][k];rows=[json.loads(x) for x in raw.splitlines()];need(H(raw)==q['trace_sha']==d['trace_sha']==sf['trace_sha'] and H(rb)==d['report_sha']==sf['report_sha'] and q['key']==key and q['registration_sha']==h('reg') and q['authorization_sha']==h('auth') and q['tick']==572 and not q['terminal'] and q['short_scope'] and q['battle_roots']==128 and q['prep_roots']==15 and len(rows)==143,'each short tape exactly bounded, not natural outcome')
   prev=None;seq0=[];shots=[0,0];events=[];over=[0,0];C=collections.Counter(interventions=0);first=None
   for j,x in enumerate(rows):
    need(x['tick']==4*j and (prev is None or prev==x['before_sha']) and len(x['public_sha'])==2,'original tape and selected legal action')
    prev=x['after_sha'];seq0.append([x['actions'],x['before_sha'],x['after_sha']]);events+=x['events'];shots=[u+v for u,v in zip(shots,x['emitted'])];over=[u+int(v>100) for u,v in zip(over,x['ms'])]
    if x['tick']<60:continue
    C['battle_roots']+=1;need(x['legal'][x['nn']] and x['legal'][x['actual']] and not x['legal_fire'] and not x['actions'][seat].get('fire'),'all actual no own legal fire or emission request')
    p=x['wall_prior'];proposal=p.get('proposal');changed=x['nn']!=x['actual']; C['proposals']+=proposal is not None
    if changed:
     need(arm=='B' and p['changed'] and p['reason']=='wall_reduced_and_route_potential_improved' and proposal==x['actual'] and x['actual']%2==1,'intervention exclusively legal nonfire strict wall and potential')
     cand=next(q0 for q0 in p['candidates'] if q0['index']==proposal)
     need(cand['eligible'] and cand['wall']<p['baseline']['wall_correction'] and cand['potential']<p['baseline_potential'],'actual original four-frame candidate improvement')
     change.append((k,x['tick'],x['nn'],x['actual']));C['interventions']+=1
    if x['own_injury'] and first is None:first=x['tick']
    for t in x['frames']:
     y=t['positions'][seat];dx=y[2]-y[0];dy=y[3]-y[1];norm=math.hypot(dx,dy);C['physics_frames']+=1;C['wall_frames']+=math.dist(y[2:4],y[4:6])>1e-8
     if norm>0:C['wall_removed_along_command']+=norm-((y[4]-y[0])*dx+(y[5]-y[1])*dy)/norm
   need(prev==q['end_sha']==d['end_sha'] and shots==q['shots']==d['shots'] and events==q['events'] and over==q['over100']==d['over100'] and first==q['first_damage']==d['first_damage'],'original actual independent C state/shot/clock match')
   hit=[sum(x['owner']==j and x['victim']!=j for x in events)for j in (0,1)];sfhit=[sum(x['owner']==j and x['victim']==j for x in events)for j in (0,1)]
   need(hit==q['hits']==d['hits'] and sfhit==q['selfhits']==d['selfhits'] and shots[seat]==hit[seat]==sfhit[seat]==0 and C['wall_frames']==q['wall_frames']==d['wall_frames'] and math.isclose(C['wall_removed_along_command'],d['wall_removed_along_command'],abs_tol=1e-9) and C['physics_frames']==d['frames']==512,'real impact and actual movement correction')
   C.update(keys=1,windows=0,preinjury_windows=0,requests=0,own_shots=0,own_hits=0,selfhits=0,opponent_hits=hit[1-seat],injured=int(first is not None),over100=over[seat],any_overdeadline=int(any(over)));A[arm].update(C);seq[k]=seq0
 need(len(seen)==16 and len(change)==7 and change==[(x['key'],x['tick'],x['old'],x['new_index'])for x in i['interventions']] and sum(seq[f'{k}-{j}-A']==seq[f'{k}-{j}-B'] for k in range(4)for j in (0,1))==s['full_actions_identical']==s['full_states_identical']==i['identical_pairs']==6 and i['nn_samples']==87,'actual seven interventions, six identical pairs, no fake new independent')
 for arm,v in A.items():
  target=s['arms'][arm];need(set(v)==set(target) and all(math.isclose(n,target[k],abs_tol=1e-8) for k,n in v.items()) and all(math.isclose(n,i['arms'][arm][k],abs_tol=1e-8) for k,n in v.items()),'actual arm aggregate independently verified')
 need(A['A']['wall_frames']==65 and A['B']['wall_frames']==5 and A['A']['opponent_hits']==A['B']['opponent_hits']==4 and A['A']['injured']==A['B']['injured']==2 and A['A']['over100']==2 and A['B']['over100']==0,'actual wall improvement no attack or injury gain')
 return dict(schema='katatank-r193-actual-wall-short-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(registered=16,actual_short=16,natural=0,layout_classes=2,topology_classes=1,own_nn_independent_samples=87,arms={k:dict(v)for k,v in A.items()},actual_changed_actions=len(change),identical_pairs=6),scope='All16 fixed own synthetic 8x5 near-wall short courses (two physical mirror classes one topology). Exact independent original C both public outcomes, all8192 physical frames, actual seven interventions and sampled87 NN forward, all actual candidate four-frame wall/potential. No new window, emission, hit, selfhit or improvement in actual enemy injuries; 65→5 wall correction and42.8→.076 movement loss not strength. Own response only archived/source-bound, no rerun opponent. None natural, no training or Baby, local clock not official.',may_promote=False,open=[dict(id='COURSE_REACH_BEFORE_INJURY',diagnosis='Four-frame wall route intervention substantially reduced actual historical short wall projection65→5, but only 7 decisions changed and 0 new certified windows/hits or injury benefit. Six of eight fixed pairs identical. No natural test warranted.',acceptance='Stop this single-factor wall rule. Test independently registered viable self-safety/evasion with real first injury feedback and actual bounded original-C branch visits; keep mask/fire and full outcomes independent, require actual new legal emission/hit before full natural. No promotion by lower wall projection.')])
