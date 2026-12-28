import tempfile,unittest
from pathlib import Path
from contextlib import contextmanager
import numpy as np,torch
from katatank.policy_target_schema import *
from katatank.puct_bridge import build_puct
from katatank.nn_model import build_model,forward
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.search_data import save,read
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture
from katatank.td_targets import build_td,targets
from katatank.trainer_step import TrainerStep,loss_parts
class Target(unittest.TestCase):
    def test_original_fixture(self):
        v=np.array([100,20]);p=np.array([.6,.4]);u=np.array([.5,-.3]);l=np.array([1,1],bool)
        with tempfile.TemporaryDirectory() as d:
            dll=build_puct(d)
            q,z=policy_target(v,v,p,u,l,12,dll=dll)
            np.testing.assert_array_equal(q,[100,5]);np.testing.assert_allclose(z,[100/105,5/105])
            np.testing.assert_array_equal(policy_target(v,v,p,u,l,12,is_root=False)[0],[100,20])
            np.testing.assert_array_equal(policy_target(v[::-1],v[::-1],p[::-1],u[::-1],l,12)[0],[5,100])
            for kw in (dict(lcb=True),dict(noise=True),dict(go=True)):
                with self.assertRaises(ValueError):policy_target(v,v,p,u,l,12,**kw)
            with self.assertRaises(ValueError):policy_target(v,v,p,u,np.array([1,0],bool),12)
            for weights,expected in (([1,1],[10,10]),([60000,20000],[30000,10000])):
                vv=np.array(weights);np.testing.assert_array_equal(policy_target(vv,vv,p,u,l,12,is_root=False,prune=0)[0],expected)
    def test_replay_learner(self):
        torch.set_num_threads(1);torch.manual_seed(314)
        e=NetworkEvaluator(build_model("b2c16"))
        with tempfile.TemporaryDirectory() as d:
            graph=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def search():
                with GraphTable(graph) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),2,policy_target_profile=LCB_PROFILE,cpuct_exploration=1.1) as s:yield s
            a=fixture(2);a.match.S.maxTick=68
            data=collect_search_game(a,e,search,8,8,processed_targets=True)
            # Actual same fixed initial arena + same seed + same frozen evaluator,
            # complete two trajectories; LCB target-only must never change behavior.
            @contextmanager
            def no_lcb():
                with GraphTable(graph) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),2,policy_target_profile=PROFILE,cpuct_exploration=1.1) as s:yield s
            baseline=collect_search_game(a,e,no_lcb,8,8,processed_targets=True)
            for key in ("root_joint_offsets","root_joint_actions","root_joint_counts","search_visits","search_q_wl","chosen","joint_replay","root_values","terminal_points","terminal_state_sha256"):
                np.testing.assert_array_equal(data[key],baseline[key])
            assert not np.array_equal(data["target_int16"],baseline["target_int16"])
            print("LCB_TARGET_ONLY_ACTUAL_TAPE_EQUAL",len(data["joint_replay"]),data["terminal_state_sha256"],flush=True)
            path=Path(d)/"v2.npz";save(path,data,a,e.fingerprint);got=read(path,a,e.fingerprint)
            for k,v in data.items():np.testing.assert_array_equal(v,got[k])
            for key in ("target_int16","target_normalized","target_utility_sq","root_joint_counts","search_visits","chosen"):
                bad={**data,key:data[key].copy()};bad[key].flat[0]+=1
                with self.assertRaises(ValueError):save(Path(d)/"bad.npz",bad,a,e.fingerprint)
            model=build_model("b2c16");trainer=TrainerStep(model,8);td=targets(build_td(d),got,361);rows=np.arange(8)
            # Actual learner receives independently reconstructed processed policy.
            pred=loss_parts(model,got,td,rows)
            sp,g,l,i,p=[torch.from_numpy(got[k][rows]) for k in ("spatial","global_input","legal","cell","prep")]
            logits=forward(model,sp,g,l,i,p)[0][:,0].masked_fill(~l,-5000.)
            expected=-(logits.log_softmax(1)*torch.from_numpy(got["target_normalized"][rows]).float()).sum()
            self.assertAlmostEqual(float(pred[0]),float(expected),places=4)
            with self.assertRaises(ValueError):loss_parts(model,got,td,rows,auxiliary=True)
            before=next(model.parameters()).detach().clone();metric=trainer.step(got,td,rows)
            self.assertFalse(torch.equal(before,next(model.parameters())))
            print("REAL_REPLAY_AND_LEARNER",len(got["seat"]),int(np.any(got["target_normalized"]!=got["search_visits"]/got["search_visits"].sum(1,keepdims=True),axis=1).sum()),metric,flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
