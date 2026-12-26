"""Real network-driven short-game integration, not a strength or speed benchmark."""
import hashlib,tempfile,unittest
import numpy as np
import torch
from katatank.nn_model import build_model
from katatank.nn_features import ACTIONS
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game,policy_value_smoke_loss
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture

class NetworkSearchSmoke(unittest.TestCase):
    def test_actual_visits_replay_and_gradients(self):
        torch.manual_seed(123);torch.set_num_threads(2)
        model=build_model("b2c16");e=NetworkEvaluator(model)
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);stats=build_node_stats(d);puct=build_puct(d);fpu=build_fpu(d);sel=build_selection(d);back=build_recompute(d)
            # 68-tick fixture explicitly shortened. Fresh table per decision.
            from contextlib import contextmanager
            @contextmanager
            def search():
                with GraphTable(g) as table,SimultaneousSearch(table,stats,puct,fpu,sel,back,e,e.fingerprint.encode(),2) as s:
                    yield s
            a=fixture(2);a.match.S.maxTick=68
            data=collect_search_game(a,e,search,4,8)
            np.testing.assert_array_equal(data["search_visits"].sum(1),4)
            self.assertEqual(data["end_tick"],68)
            b=a.clone()
            for joint in data["joint_replay"]:
                b.advance([dict(ACTIONS[k]) if k>=0 else {} for k in joint])
            self.assertTrue(b.terminal)
            raw,changes=b.native_state_bytes()
            self.assertEqual(hashlib.sha256(raw+bytes(changes)).hexdigest(),data["terminal_state_sha256"])
            pts,_=b.scores()
            np.testing.assert_allclose(data["terminal_points"],[pts[i] for i in range(2)])
            model.train()
            loss=policy_value_smoke_loss(model,data)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for p in (model.policy_head.conv2p.weight,model.policy_head.linear_pass2.weight,model.value_head.linear_valuehead.weight):
                self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(float(p.grad.abs().sum()),0)
            print("REAL_SEARCH_VISIT_SMOKE",len(data["seat"]),int(data["search_visits"].sum()),data["terminal_points"].tolist(),float(loss.detach()),flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
