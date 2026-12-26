"""External-to-candidate regression probes. No candidate test imports.
Run on the original vulnerable checkpoint and on the proposed fix.
This verifies selected counterexamples, not total semantic equivalence.
"""
import sys,json,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from katatank.native_arena import NativeArena
from katatank.trajectory import collect,UniformFixture,ModelPrior,read

def initial():
    m=dict(width=1728,height=1152,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
    a=NativeArena(m,[dict(x=300,y=300,angle=0),dict(x=450,y=300,angle=0)],["assault"]*2,seed=12)
    a.match.S.maxTick=68
    return a

def rejects(fn):
    try:fn()
    except (ValueError,RuntimeError):return True
    return False

class FakeTensor:
    def __init__(self,a):self.a=a
    def detach(self):return self
    def cpu(self):return self
    def contiguous(self):return self
    def numpy(self):return self.a
class FakeModel:
    def __init__(self):self.w=np.array([1.],np.float32)
    def eval(self):return self
    def state_dict(self):return {"w":FakeTensor(self.w)}
class MutablePrior(ModelPrior):
    def __call__(self,rows):return UniformFixture()(rows)

def main():
    d=collect(initial(),UniformFixture(),1,"independent-fixture")
    def load_edit(edit):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"x.npz";bad={k:v.copy() for k,v in d.items()}
            edit(bad);np.savez_compressed(p,**bad);return read(p)
    def illegal(x):x["chosen"][0]=36
    def prior(x):x["prior"][0,36]=1
    def labels(x):x["terminal_points"][0]+=7
    def pair(x):x["pairwise_outcome"][0]=[0,0,0]
    def seat(x):x["seat"][0]=9
    def nonfinite(x):x["spatial"][0,0,0,0]=np.nan
    def false_visits(x):x["search_visits"]=x["prior"]
    m=FakeModel();p=MutablePrior(m);m.w[0]=2.
    checks={name:rejects(lambda e=edit:load_edit(e)) for name,edit in [
        ("illegal_action",illegal),("illegal_prior",prior),("forged_terminal_points",labels),
        ("forged_pairwise_target",pair),("invalid_seat",seat),("nonfinite_features",nonfinite),("prior_as_visits",false_visits)]}
    checks["stale_model_fingerprint"]=rejects(lambda:collect(initial(),p,1,"mutated-model"))
    good=load_edit(lambda x:None)
    assert np.array_equal(good["chosen"],d["chosen"])
    print(json.dumps(checks,sort_keys=True))
    expected=sys.argv[1]=="fixed"
    if not all(v==expected for v in checks.values()):sys.exit(1)
if __name__=="__main__":main()
