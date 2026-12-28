import copy,unittest
from katatank.duel_ci_snapshot import normalize,REPO,BRANCH,WORKFLOW,STEPS
class Snapshot(unittest.TestCase):
 def test_startup_zero_is_not_missing_or_a_pass(self):
    H='a'*40;run=dict(id=2,head_sha=H,head_branch=BRANCH,event='push',path=WORKFLOW,head_repository={'full_name':REPO},html_url='https://github.com/'+REPO+'/actions/runs/2',triggering_actor={'login':'fixture'},status='completed',conclusion='startup_failure')
    cm=dict(sha=H,commit={'tree':{'sha':'b'*40}});j={'total_count':0,'jobs':[]}
    r=normalize(run,j,cm,H);self.assertFalse(r['live_three_way_pass']);self.assertEqual(r['jobs'],{});self.assertEqual(r['executed_jobs'],0)
    for k in ('path','event','head_sha','head_branch'):
        z=copy.deepcopy(run);z[k]='other'
        with self.assertRaises(ValueError):normalize(z,j,cm,H)
 def test_exact_step_not_just_a_green_job(self):
    H='a'*40;r=dict(id=3,head_sha=H,head_branch=BRANCH,event='push',path=WORKFLOW,head_repository={'full_name':REPO},html_url='',triggering_actor={'login':'fixture'},status='completed',conclusion='success')
    cm=dict(sha=H,commit={'tree':{'sha':'b'*40}});jobs=[dict(head_sha=H,run_id=3,name=k.replace('/',' / '),conclusion='success',steps=[dict(name=v,conclusion='success')]) for k,v in STEPS.items()];j=dict(total_count=len(jobs),jobs=jobs)
    self.assertTrue(normalize(r,j,cm,H)['independent_semantics_executed']);jobs[-1]['steps'][0]['name']='checkout'
    self.assertFalse(normalize(r,j,cm,H)['independent_semantics_executed'])

 def test_independent_staging_cannot_be_a_candidate_run(self):
    from katatank.duel_ci_snapshot import controller_stage,STAGE,CONTROL_PIN,CONTROL_RUN
    r=dict(id=CONTROL_RUN,head_sha=CONTROL_PIN,head_branch='audit-control',head_repository={'full_name':REPO},path='.github/workflows/katatank-independent.yml',event='push',conclusion='success')
    j=dict(name='controller-staging',id=160572084587,head_sha=CONTROL_PIN,run_id=CONTROL_RUN,conclusion='success',steps=[dict(name=STAGE,conclusion='success')],html_url='')
    js=dict(total_count=1,jobs=[j]);self.assertTrue(controller_stage(r,js)['valid']);j['steps'][0]['conclusion']='skipped';self.assertFalse(controller_stage(r,js)['valid'])
    r['head_branch']=BRANCH
    with self.assertRaises(ValueError):controller_stage(r,js)
