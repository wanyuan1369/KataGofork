import tempfile,unittest
import numpy as np
from katatank.td_targets import build_td,mixture,factors,targets

class TDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.dll=build_td(cls.tmp.name)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_original_mixture_against_independent_geometric_weights(self):
        rng=np.random.default_rng(123)
        for _ in range(1000):
            n=int(rng.integers(1,30));v=rng.dirichlet([1,1,1],size=n);i=int(rng.integers(n))
            f=float(rng.choice([0.,1.,*factors(361),rng.random()]))
            k=np.arange(n-i);weights=f*(1-f)**k;weights[-1]=(1-f)**k[-1]
            np.testing.assert_allclose(mixture(self.dll,v,i,f),weights@v[i:],atol=1e-7,rtol=1e-6)
    def test_fixed_seat_terminal_and_dead_seat(self):
        d=dict(schema="katatank-search-visits-v1",source="simultaneous_marginal_search",
            root_values=np.array([[[.2,0],[-.2,0],[.8,0],[-.8,0]],[[.4,0],[-.4,0],[.1,0],[99,99]]]),
            terminal_points=np.array([100,200/3,100/3,0]),seat=np.array([0,1,2,3,0,1,2]),
            tick=np.array([0]*4+[4]*3),joint_replay=np.array([[7]*4,[7,7,7,-1]]))
        t=targets(self.dll,d,361)
        self.assertEqual(t.shape,(7,3,3))
        for k,f in enumerate(factors(361)):
            self.assertAlmostEqual(t[3,k,0],f*.1,places=6)
            self.assertAlmostEqual(t[4,k,0],f*.7+(1-f),places=6)
        d["tick"][4]=0
        with self.assertRaises(ValueError):targets(self.dll,d,361)
