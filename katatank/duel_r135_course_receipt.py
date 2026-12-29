"""Complete eight actual offline ordinary joint courses; four truly unique."""
import collections,json,zipfile,hashlib,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_forked_training_receipt import totals
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-r135-full-joint-ordinary-unique-v1'
def arrays(p):
 out={}
 with zipfile.ZipFile(p) as z:
    for n in z.namelist():
       need(n.endswith('.npy') and n not in out,'NPZ unique array')
       h=hashlib.sha256()
       with z.open(n) as f:
          for block in iter(lambda:f.read(1<<20),b''):h.update(block)
       out[n]=h.hexdigest()
 return out
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R135FullOrdinaryUniqueCourse' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r=read(f['registration']);auth=read(f['auth']);z=read(f['result']);a=read(f['independent']);need(auth['approved_to_run'] and auth['registration_sha']==h('registration')==a['registration_sha'] and auth['performance_profile_report_sha']==h('profile') and not r['source']['dirty'] and a['source']==r['source'] and len(r['plans'])==len(z['games'])==8,'actual fixed full course authorization and source')
 for k,sha in a['source_files'].items():need(H((f['independent'].parent/k).read_bytes())==sha,'independent raw pergame proof')
 need(a['all_games']['rows']==7656 and a['all_games']['roots']==3828 and a['all_games']['joint_visits']==30624 and a['all_games']['seat_edges']==61248 and a['all_games']['over100']==3620 and a['unique_games']['rows']==3828 and a['unique_games']['roots']==1914 and a['unique_games']['joint_visits']==15312 and a['unique_games']['over100']==1803,'all source and exact unique scope')
 b=f['registration'].parent;AR={};td={};summary=collections.Counter();unique=collections.Counter();keys=set()
 for x in z['games']:
    i=x['index'];need(i not in keys and 0<=i<8,'actual assigned key');keys.add(i);d=b/str(i);q=read(d/'report.json');t=read(d/'trace.json');j=read(f['independent'].parent/f'game-{i}.json');p=d/'learner-view.npz';N=x['rows'];n=x['roots']
    need(N==2*n==q['rows'] and n==q['roots']==len(t['root_trace']) and x['report_sha']==H((d/'report.json').read_bytes())==j['report_sha'] and q['sha256']['trace.json']==H((d/'trace.json').read_bytes()) and q['sha256']['learner-view.npz']==H(p.read_bytes()) and q['sha256']['td.npy']==H((d/'td.npy').read_bytes()) and j['registration_sha']==h('registration') and j['source']==r['source'],'all complete arrays and trace source')
    need(x['points']==q['points'] and x['terminal_hp']==q['terminal_hp'] and x['self_hits']==q['self_hits']==[0,0] and x['strict_windows']==q['strict_preinjury_windows'] and x['over100']==q['over100'] and q['over100']==sum(y['actual_joint_ms']>100 for y in t['root_trace']) and x['active']==q['solo_active_cause'] and not q['strict_deployment_eligible_all_root_clock'] and x['eligible']==x['applied']==q['asymmetry_eligible_seat_rows']==q['asymmetry_applied_seat_rows']==0 and x['proposal']==q['asymmetry_proposal_seat_rows'],'no hidden timing exceptions or prior actually applied')
    raw=numeric(p,'search_visits',(N,37),'<i4','i');leg=numeric(p,'legal',(N,37),'|b1','?');pr=numeric(p,'target_normalized',(N,37),'<f8','d');tar=numeric(p,'target_int16',(N,37),'<i2','h');actual=numeric(p,'joint_replay',(n,2),'<i2','h');chosen=numeric(p,'chosen',(N,),'<i8','q');off=numeric(p,'root_joint_offsets',(n+1,),'<i8','q');counts=numeric(p,'root_joint_counts',(off[-1],),'<i4','i');acts=numeric(p,'root_joint_actions',(off[-1],2),'<i2','h');prep=numeric(p,'prep',(N,),'|b1','?')
    for row in range(N):
       need(sum(raw[row])==8 and all(v>=0 and (leg[row][j] or v==0) for j,v in enumerate(raw[row])) and all(t>=0 and (leg[row][j] or t==0) for j,t in enumerate(tar[row])) and max(abs(a-c) for a,c in zip(pr[row],totals(tar[row])))<1e-10 and leg[row][chosen[row]],'actual labeled legal root')
    need(off[0]==0,'joint offsets')
    for k in range(n):
       cc=[collections.Counter(),collections.Counter()];lo,hi=off[k:k+2];need(lo<hi and sum(counts[lo:hi])==8 and tuple(chosen[2*k:2*k+2])==actual[k],'actual joint visits/behavior')
       for pair,v in zip(acts[lo:hi],counts[lo:hi]):
          need(v>0 and all(0<=a0<37 for a0 in pair),'actual joint edge')
          for s,a0 in enumerate(pair):cc[s][a0]+=v
       need(all(tuple(cc[s][j] for j in range(37))==raw[2*k+s] for s in (0,1)),'raw joint seat marginal reconstructed')
    mcount=sum(sum(v>0 for v in h0)>1 for h0 in raw);pcount=sum(sum(v>0 for v in h0)>1 for h0 in tar);fr=sum(any(is_fire(j) and v>0 for j,v in enumerate(h0)) for h0 in tar);fire_selected=sum(is_fire(v) for v in chosen)
    need(mcount==q['raw_multiaction_rows']==x['raw_multi'] and pcount==q['target_multiaction_rows']==x['processed_multi'] and fr==q['fire_target_rows']==x['fire_target_rows'],'actual root support')
    ar=arrays(p);need(len(ar)==35,'full labelled fields');AR[i]=ar;td[i]=H((d/'td.npy').read_bytes());facts=dict(roots=n,rows=N,proposal=x['proposal'],eligible=x['eligible'],applied=x['applied'],over100=x['over100'])
    summary.update(facts)
    if i%2==0:unique.update(dict(rows=N,roots=n,raw_multi=mcount,processed_multi=pcount,fire_target_rows=fr,fire_selected_rows=fire_selected,prep_rows=sum(prep),strict_preinjury_windows=sum(x['strict_windows']),active_solo_causes=sum(x['active']),storm=sum(x['storm'])))
 need(keys==set(range(8)) and summary==z['all_games']==dict(roots=3828,rows=7656,proposal=10,eligible=0,applied=0,over100=3620),'complete natural all assigned games, no prior intervention')
 need(all(AR[i]==AR[i+1] and td[i]==td[i+1] for i in (0,2,4,6)) and all(x['all_npz_array_sha_and_td_exact'] for x in a['pairs']) and z['unique_game_count']==4 and unique==dict(rows=3828,roots=1914,raw_multi=3572,processed_multi=3572,fire_target_rows=46,fire_selected_rows=46,prep_rows=120,strict_preinjury_windows=2,active_solo_causes=2,storm=4),'deduplicate only exact same actual data, keep every unique')
 need(z['unique_state_seat_pairs']==3824 and z['unique_exact_row_tensor_label_signatures']==3828 and a['unique_results'][1]['terminal_hp']==[0,0] and a['unique_results'][2]['storm']==[0,4] and a['unique_results'][0]['terminal_types']==['cruiser','heavy'] and a['unique_results'][3]['terminal_types']==['cruiser','cruiser'],'actual active causes, double-death and poison not misclassified')
 return dict(schema='katatank-r135-full-joint-ordinary-unique-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(all=summary,unique_games=4,unique=unique,unique_exact_state_seat=3824,unique_original_label_signatures=3828,strict_deployment_games=0),scope='All8 actual complete natural original-C offline self-owned joint search games, independent original C feature/mask, exact LCB/TD and actions. Four pairs repeat all35 arrays and TD, only4 unique courses, one same-model and one unequal-type solo active; one both dead, one poison. Nonasymmetry applied zero, sparse proposals10 do not prove prior effect or lack thereof. All teacher matches breach100ms, do not count deployment wins. No Baby or official.',may_promote=False,open=[
    dict(id='ORDINARY_LONG_RANGE_TRANSFER',diagnosis='Four unique full ordinary natural own-search games have 3828 original labelled seat rows, true 8 visits per root, all actual prep plus full movement. 46 rows positive own fire targets, just 2 preinjury windows and no prior intervention. Every teacher game over100ms, two actual active causes (one equal type), both-dead and poison included. Duplicate pair arrays exactly equal.',acceptance='Train matched complete genuine unique corpus once under fixed original learner budget and compare frozen parent/child on independently registered new normal maps vs stronger self-owned official-game raw response. No weaker V3-only win promotion.'),
    dict(id='NATIVE_OPPONENT_RESPONSE_COVERAGE',diagnosis='Observed conditional asymmetry proposal10/eligible0/applied0 under sparse 8-visit paired prior. Full own V3 teacher data exists but fails to test asymmetry hypothesis and excludes real attack behavior documented separately.',acceptance='Complete independent official-game legal raw-response conditioned original own-label training; classify actual visited safe responses and unknown rather than claiming all possible enemy reactions or copying Baby.')
 ])
