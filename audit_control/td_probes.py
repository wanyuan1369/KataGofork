"""Independent TD oracle; no candidate tests imported."""
import json,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from katatank.td_targets import build_td,targets
def main():
    rng=np.random.default_rng(991)
    with tempfile.TemporaryDirectory() as d:
        lib=build_td(d)
        tested=0
        for n in (2,4,6):
            for steps in (1,5,19):
                wl=rng.uniform(-1,1,(steps,n))
                pts=np.arange(n,dtype=float)*100/(n-1)
                rng.shuffle(pts)
                data=dict(schema="katatank-search-visits-v1",source="simultaneous_marginal_search",
                    root_values=np.stack((wl,np.zeros_like(wl)),axis=-1),terminal_points=pts,
                    seat=np.tile(np.arange(n),steps),tick=np.repeat(np.arange(steps)*4,n),
                    joint_replay=np.full((steps,n),7))
                actual=targets(lib,data,361)
                for row,(t,i) in enumerate(zip(data["tick"],data["seat"])):
                    for k,c in enumerate((.176,.056,.016)):
                        f=1/(1+361*c);seq=np.r_[(wl[t//4:,i]+1)/2,pts[i]/100]
                        # Closed form with terminal residual, not candidate implementation.
                        expected=float(np.dot(seq[:-1],f*(1-f)**np.arange(len(seq)-1))+(1-f)**(len(seq)-1)*seq[-1])
                        np.testing.assert_allclose(actual[row,k],[expected,1-expected,0],rtol=1e-6,atol=1e-7)
                        tested+=1
                # Alter only another seat's search values. Own TD must not change.
                data["root_values"][:,1,0]*=-1
                changed=targets(lib,data,361)
                np.testing.assert_array_equal(actual[data["seat"]==0],changed[data["seat"]==0])
                data["source"]="network_prior"
                try:targets(lib,data,361)
                except ValueError:pass
                else:raise AssertionError("prior provenance accepted")
        print(json.dumps(dict(td_reference_cases=tested,seat_isolation=True,prior_rejected=True)))
if __name__=="__main__":main()
