"""Actual two-model native games with both seat assignments and terminal replay."""
import tempfile,unittest
from contextlib import contextmanager
import torch
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch
from katatank.gatekeeper import evaluate_pairs,digest,gate_decision
from katatank.nn_features import ACTIONS
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture
class GateSmoke(unittest.TestCase):
    def test_two_actual_models_and_paired_replay(self):
        torch.manual_seed(901);torch.set_num_threads(2)
        c=NetworkEvaluator(build_model("b2c16"));b=NetworkEvaluator(build_model("b2c16"))
        self.assertNotEqual(c.fingerprint,b.fingerprint)
        a=fixture(2);a.match.S.maxTick=8;before=digest(a)
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def factory(e):
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
            out=evaluate_pairs([("fixture",a)],c,b,factory,playouts=2)
            self.assertEqual(out["games"],2)
            self.assertEqual([x["seat"] for x in out["results"]],[0,1])
            for x in out["results"]:
                ar=a.clone()
                for joint in x["joint_replay"]:ar.advance([dict(ACTIONS[k]) if k>=0 else {} for k in joint])
                self.assertTrue(ar.terminal);self.assertEqual(digest(ar),x["terminal_hash"])
                self.assertEqual(ar.scores()[0][x["seat"]]/100,x["points"])
                self.assertEqual(x["candidate"],c.fingerprint);self.assertEqual(x["baseline"],b.fingerprint)
            self.assertEqual(digest(a),before);self.assertEqual(out["promotion"],"NOT_AUTHORIZED")
            self.assertEqual(out["accepted_by_score"],gate_decision([x["points"] for x in out["results"]])["accepted_by_score"])
            print("REAL_PAIRED_GATE",out["games"],out["candidate_points"],out["accepted_by_score"],flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
