"""Exercise retained original Go losses, never supply Go labels to tank training."""
import unittest
import torch
from katatank.loss_policy import METHODS,tank_loss,original_go_reference
from katatank.nn_model import build_model
class RetainedLossSmoke(unittest.TestCase):
    def test_original_go_reference_all_loss_methods(self):
        torch.manual_seed(103);torch.set_num_threads(2)
        model,m=original_go_reference()
        model.train()
        n=2;p=model.pos_len
        spatial=torch.randn(n,22,p,p)*.1;spatial[:,0]=1
        glob=torch.randn(n,19)*.1
        out=model.postprocess_output(model(spatial,glob))[0]
        policy,value,td,tdscore,owner,scoring,future,seki,mean,stdev,lead,var,err,serr,belief=out
        w=torch.ones(n);mask=torch.ones(n,p,p);area=mask.sum((1,2))
        probs=torch.softmax(torch.randn(n,p*p+1),1)
        vp=torch.softmax(torch.randn(n,3),1);tp=torch.softmax(torch.randn(n,3,3),2)
        target=torch.zeros(n,p,p);target[:,0]=1.;target[:,1]=-1.
        scalar=torch.tensor([1.,-1.]);score=torch.zeros(n,3)
        dist=torch.softmax(torch.randn_like(belief),1)
        vals={
          "loss_policy_player_samplewise":m.loss_policy_player_samplewise(policy[:,0],probs,w,w),
          "loss_policy_opponent_samplewise":m.loss_policy_opponent_samplewise(policy[:,1],probs,w,w),
          "loss_qvalues_samplewise":sum(m.loss_qvalues_samplewise(policy[:,0],policy[:,1],probs*2-1,probs,torch.ones_like(probs),w)),
          "loss_value_samplewise":m.loss_value_samplewise(value,vp,w,w),
          "loss_td_value_samplewise":m.loss_td_value_samplewise(td,tp,w,w),
          "loss_td_score_samplewise":m.loss_td_score_samplewise(tdscore,score,w,w),
          "loss_ownership_samplewise":m.loss_ownership_samplewise(owner,target,w,mask,area,w),
          "loss_scoring_samplewise":m.loss_scoring_samplewise(scoring,target,w,mask,area,w),
          "loss_futurepos_samplewise":m.loss_futurepos_samplewise(future,torch.stack((target,target),1),w,mask,area,w),
          "loss_seki_samplewise":m.loss_seki_samplewise(seki,target,target,w,mask,area,w,True,False)[0],
          "loss_scoremean_samplewise":m.loss_scoremean_samplewise(mean,scalar,w,w),
          "loss_scorebelief_cdf_samplewise":m.loss_scorebelief_cdf_samplewise(belief,dist,w,w),
          "loss_scorebelief_pdf_samplewise":m.loss_scorebelief_pdf_samplewise(belief,dist,w,w),
          "loss_scorestdev_samplewise":m.loss_scorestdev_samplewise(stdev,belief,w),
          "loss_lead_samplewise":m.loss_lead_samplewise(lead,scalar,w,w),
          "loss_variance_time_samplewise":m.loss_variance_time_samplewise(var,w,w,w),
          "loss_shortterm_value_error_samplewise":m.loss_shortterm_value_error_samplewise(err,td,tp,w,w),
          "loss_shortterm_score_error_samplewise":m.loss_shortterm_score_error_samplewise(serr,tdscore,score,w,w),
        }
        self.assertEqual(set(vals),set(METHODS))
        for k,v in vals.items():self.assertTrue(torch.isfinite(v).all(),k)
        sum(v.sum() for v in vals.values()).backward()
        for k in ("conv_ownership","conv_scoring","conv_futurepos","conv_seki","linear_s2","linear_s2off","linear_s2par","linear_s3","linear_smix"):
            grads=[p.grad for p in getattr(model.value_head,k).parameters()]
            self.assertTrue(all(v is not None and torch.isfinite(v).all() for v in grads),k)
        self.assertGreater(m.state_dict()["moving_unowned_proportion_weight"],0)
        # Original Go reference must not enter the tank optimizer.
        from katatank.trainer_step import TrainerStep
        # TrainerStep historically checks configuration not projection shape;
        # the stricter boundary is added below.
        with self.assertRaises(ValueError):TrainerStep(model,2)
        for k,status in METHODS.items():
            if status!="active":
                with self.assertRaisesRegex(ValueError,"not enabled"):tank_loss(m,k)
        print("RETAINED_GO_LOSSES",len(vals),"finite_backward",flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
