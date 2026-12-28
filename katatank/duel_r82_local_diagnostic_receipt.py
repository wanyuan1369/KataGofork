"""Verify fixed independent probe source and local results without claiming
the remote separately controlled workflow passed its branch admission gate."""
import hashlib,json,re
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-fixed-controller-local-probes-v1'
CONTROL='27fd3badfe90f3f8547c5b0dbf6e188c4461839b'
PORT='95ba9024c48ac12eb49d5a7b43dcf768fd7f68c5'
BLOBS={'semantic':'d89b4cdd98662152b663406af0d62ae41dc8e803','simultaneous':'f78ede587421e06693d8f3d72abd128dc6f42dc5','td':'c1386fb99fa760eefd32666ca875e072e85f57e4'}
def objectid(b):return hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R82FixedLocalProbe' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m)
 rem=read(f['remote']);ci=read(f['ci']);need(rem['candidate']==ci['sha']==PORT and rem['control']==CONTROL and rem['remote_run']==ci['run_id']==52291710844,'wrong bound remote')
 jobs={v['name']:v for v in ci['jobs']};guard=[rem['semantic_job']]+list(rem['other_jobs'].values());need({x['id'] for x in guard}=={v['id'] for k,v in jobs.items() if k in ('separate-controller / semantic-probes','separate-controller / independent','separate-controller / optimizer-probes')} and all(any('merge-base --is-ancestor' in y for y in x['lines']) and any('CANDIDATE: '+PORT in y for y in x['lines']) and any('Process completed with exit code 1' in y for y in x['lines']) for x in guard),'remote guard not observed')
 need(all(jobs[k]['conclusion']=='failure' for k in ('separate-controller / semantic-probes','separate-controller / independent','separate-controller / optimizer-probes')),'not current failed gate')
 for k,o in BLOBS.items():need(objectid(f[k+'_script'].read_bytes())==o,'fixed probe script changed')
 need(f['exit'].read_text()=='semantic=0\nsimultaneous=0\ntd=0\n','incomplete local execution')
 s=read(f['semantic_log']);t=read(f['td_log']);a=read(f['simultaneous_log']);names={'forged_pairwise_target','forged_terminal_points','illegal_action','illegal_prior','invalid_seat','nonfinite_features','prior_as_visits','stale_model_fingerprint'}
 need(set(s)==names and all(v is True for v in s.values()),'semantic probe failures')
 need(t==dict(td_reference_cases=900,seat_isolation=True,prior_rejected=True),'TD probe failures')
 need([v['mode'] for v in a]==[2,4,6] and all(v['terminal_replay'] is True and v['visits_per_seat']==[9]*v['mode'] and v['joint_children']==3 for v in a),'conditional joint probes')
 return dict(schema='katatank-fixed-controller-local-probe-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(remote_branch_admission=False,remote_run=ci['run_id'],local_fixed_original_semantic=s,local_simultaneous=a,local_td=t,runtime=read(f['runtime'])),scope='Exact external controller source probes replayed in local cloud Python/Torch versions, not independent workflow authorization or comprehensive optimizer/semantic verification; no new games.',may_promote=False,open=[dict(id='INDEPENDENT_CONTROLLER_SCOPE',diagnosis='Fixed controller rejects this experimental branch before three independent suites execute. Original locally executed 8 semantic tamper probes, 2/4/6-seat joint controls and 900-value TD references pass; local dependency versions differ and no third-party branch approval exists.',acceptance='Independent controlling owner explicitly authorizes exact reviewed experimental ref/SHA in their fixed validation scope, keeps all mandatory probes and live upstream gate; no candidate-side workflow approval or fork pristine master change. Preserve real local source-probe diagnostics but require actual successful independent candidate/optimizer/persistent workflow outcomes before release.')])
