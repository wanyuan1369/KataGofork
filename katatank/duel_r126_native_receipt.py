"""Actual newly registered ordinary-size native development diagnostic.

A result is invalid if any timed call exceeds the limit. No retry, no
server parity claim, and no reconstruction of the private opponent.
"""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r126-native-ordinary-diagnostic-v1'
FILE='99c2c81687f6c31e9419e709ab819dd714e1286a7394c6cd29970ea05cdb2887'
ELF='078d874665466ab721735fda1f62ab277403e77af1987721c0b4041bbc60fe52'
def run(root,manifest,parent):
    root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R126NativeOrdinaryAllLost' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
    r=read(f['reg']);ap=read(f['approval']);maps=read(f['maps'])
    need(r['map_sha']==h('maps')==ap['maps_sha'] and h('reg')==ap['reg_sha'] and ap['independent_review_sha']==h('r124_transfer_ind') and ap['source']==r['source']['commit'] and not r['source']['dirty'],'prior actual independent authorization and fixed maps')
    need(r['opponent_file_sha']==FILE and r['opponent_elf_sha']==ELF and r['worker_oid']=='341c24d8e10a901a2a679c851e1cad89338ca420' and r['pool_oid']=='a1d7b8942aaddc086b28a4407d5da36aa8883d3a' and r['decision_timeout_ms']==100 and r['startup_timeout_ms']==20000 and len(maps)==len(r['map_checks'])==4,'exact pinned opponent and rules')
    keys={(x['arm'],x['index'],x['seat']):x for x in r['keys']};need(len(keys)==len(r['keys'])==16 and set(keys)=={(a,i,s) for a in ('warm','no-warm') for i in range(4) for s in (0,1)},'fixed16 denominator')
    need(r['models']['warm'][0]==h('warm_weight') and r['models']['no-warm'][0]==h('candidate_weight'),'actual model bytes')
    for j,x in enumerate(maps):
        mp=x['map'];need(mp['width']==1728 and mp['height']==1152 and mp['cols']==18 and mp['rows']==12 and mp['cellSize']==96 and len(mp['nodes'])==216 and len(mp['walls'])==r['map_checks'][j]['wall_count'] and all(r['map_checks'][j][k] for k in ('mirrored','connected','center_clear')),'registered ordinary geometry')
        mh=H(json.dumps(mp,sort_keys=True,separators=(',',':')).encode());need(all(keys[(a,j,s)]['map_sha']==mh for a in ('warm','no-warm') for s in (0,1)),'per map keys')
    att=dict(file=FILE,library=ELF,native=True,clock=True,budget_ms=15.0);out=collections.defaultdict(collections.Counter);times={}
    base=f['reg'].parent
    for arm in ('warm','no-warm'):
        p=base/arm;report=read(p/'report.json');worker=read(p/'worker.json')
        need(report['source']==r['source']==worker['source'] and report['registration_sha']==worker['registration_sha']==h('reg') and worker['model_sha']==r['models'][arm][0] and 0<=worker['initialization_ms']<=20000 and worker['threads']==1 and len(report['facts'])==8,'genuine fixed run')
        seen=set();z=out[arm];peak=[0,0]
        for a in report['facts']:
            k=a['key'];j,s=k['index'],k['seat'];need((j,s) not in seen and k==keys[(arm,j,s)] and a['source']==r['source'] and a['model_sha']==r['models'][arm][0] and a['model_fp']==r['models'][arm][1] and a['attestation']==att and a['startup_ms']<=20000,'native startup check')
            seen.add((j,s));d=p/f'{j}-{s}';need(read(d/'result.json')==a and H((d/'trace.jsonl').read_bytes())==a['trace_sha'],'actual native trace bytes')
            rows=[json.loads(x) for x in (d/'trace.jsonl').read_text().splitlines()];ok=[x for x in rows if x['applied']];bad=[x for x in rows if not x['applied']]
            need(len(ok)==a['actual_steps'] and rows[:len(ok)]==ok and all(w['tick']==4*i for i,w in enumerate(rows)),'actual decisions, never apply invalid')
            counts=[0,0];peaks=[0.,0.];emitted=[0,0];events=[];windows=prior=0
            for i,w in enumerate(rows):
                for v in w['calls']:
                    who=v['seat'];ms=v['ms'];need(who in (0,1) and math.isfinite(ms) and ms>=0,'actual clock');counts[who]+=1;peaks[who]=max(peaks[who],ms)
                    if who!=s:need(v.get('native_attested') is True and ms<=100 and 'error' not in v,'no actual failed or degraded rival response')
                    if w['applied']:need(ms<=100 and 'error' not in v and v['action']==w['actions'][who],'actual two clock gate')
                if w['applied']:
                    need(len(w['calls'])==2 and (i==0 or w['state_before']==rows[i-1]['state_after']),'full applied trace chain')
                    emitted=[a0+b0 for a0,b0 in zip(emitted,w['emitted'])];events.extend(w['events'])
                    windows+=bool(w['own_legal_fire']);prior+=bool(w['own_legal_fire']) and (a['first_damage'] is None or w['tick']<a['first_damage'])
                    if w['tick']>=60:z['applied_action_'+str(w['own_response_index'])]+=1
            need(counts==a['calls'] and peaks==a['peaks_ms'] and emitted==a['shots'] and events==a['events'] and windows==a['own_fire_windows'] and prior==a['own_pre_damage_windows'] and ok[-1]['state_after']==a['terminal_state_sha'],'actual trace aggregate')
            z['registered']+=1;z['applied_steps']+=len(ok);z['own_shots']+=emitted[s];z['enemy_shots']+=emitted[1-s];z['own_windows']+=windows;z['prior_windows']+=prior
            need(a['own_hits']==a['own_self_hits']==a['enemy_self_hits']==0 and a['storm']==[0,0],'physical loss event class')
            z['enemy_hits']+=sum(e['owner']!=s and e['victim']==s for e in events)
            if a['valid']:
                need(a['terminal'] and a['invalid'] is None and not bad and a['score']==0 and a['native_fallback_frames']==0 and max(peaks)<=100,'strict valid native all loss')
                z['valid_losses']+=1;peak[0]=max(peak[0],peaks[s]);peak[1]=max(peak[1],peaks[1-s])
            else:
                need(not a['terminal'] and len(bad)==1 and bad[0]['tick']==a['tick']==60 and a['invalid']==bad[0]['invalid'] and a['invalid']['seat']==s and a['invalid']['reason']=='deadline' and a['invalid']['ms']>100 and 'score' not in a and a['actual_steps']==15,'invalid deadline not a defeat')
                z['own_invalid']+=1
        need(seen=={(i,s) for i in range(4) for s in (0,1)},'full per arm keys');times[arm]=peak
    need([out[k]['valid_losses'] for k in ('warm','no-warm')]==[7,7] and [out[k]['own_invalid'] for k in ('warm','no-warm')]==[1,1] and [out[k]['enemy_shots'] for k in ('warm','no-warm')]==[30,32] and [out[k]['enemy_hits'] for k in ('warm','no-warm')]==[28,28] and [out[k]['own_windows'] for k in ('warm','no-warm')]==[1,0] and all(z['own_shots']==z['prior_windows']==0 for z in out.values()) and out['warm']['applied_action_33']==1190 and out['warm']['applied_action_27']==168 and out['no-warm']['applied_action_33']==1367,'actual full strict outcomes and unchanged motion')
    return dict(schema='katatank-r126-native-ordinary-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(registered=16,effective_native_losses=14,invalid_own_deadline=2,effective_wins=0,by_arm={k:dict(v) for k,v in out.items()},valid_peaks_actor_rival_ms=times,origin=dict(baby_role='evaluation-only exact private attachment; native worker, clock/fallback attestation',baby_action_labels=False,oracle='retained actual original-C logs')),scope='Genuine pinned user attachment native opponent against public-only network on four newly authored normal-size connected grids with opposite corners. Valid fourteen all loss, two first battle deadline-invalid and unapplied, no retry. Not the locked initial eight developer roster, no site/container parity, no official submission. No opponent reconstruction or source used for training labels.',may_promote=False,open=[
        dict(id='REAL_NATIVE_WINS',diagnosis='R126 exact native opponent valid14/14 defeats, both own weights zero shots, valid losses all enemy damage before storm; no-warm applied1367/1367 battle decisions action33. Not a poison loss or successful policy.',acceptance='Measure ordinary public long-horizon movement progress with exact graph/referee physics and independent own responders; genuine active clean own transfer before repeating new native evaluation. No copied opponent actions; keep all timeouts and complete fixed denominator.'),
        dict(id='FIRST_COMBAT_DEADLINE',diagnosis='R126 two first battle tick60 cold calls >100ms, action unapplied. Must not mark losses/wins or hide first compiler cost in untimed replay.',acceptance='Measure actual initialization/first-call breakdown and precompiled original safety artifact with exact actor equivalence; strict isolated cold first and full replay timing, preserve original invalid cases. New official compliance remains separate.')
    ])
