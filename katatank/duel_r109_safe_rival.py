"""Independent self-owned public V3-valid virtual-game response, not Baby.
Use original own continuous desired chase then project to certified legal grid.
If a certified fire exists it takes precedence over motion matching; actual
referee cooldown may prevent emission. Existing own-shell freeze remains.
"""
import numpy as np
from katatank.duel_frontload_course import rival as unconstrained_rival
from katatank.nn_features import ACTIONS,encode_public
from katatank.duel_safe_fire import profile
RESPONSE_ID='r109-public-v3-nearest-chase-fire-first-v1'
FIRE=np.array([bool(a.get('fire',False)) for a in ACTIONS],dtype=bool)
def safe_rival(o,c,mask=None):
 if profile()!='locked-flight-2p-v3':raise ValueError('explicit V3 required')
 if o['phase']=='preparation':return {}
 if not o['self']['alive']:raise ValueError('no response to eliminated seat')
 if mask is None:mask=encode_public(o,c)[2]
 z=np.asarray(mask)
 if z.shape!=(len(ACTIONS),) or not np.isin(z,(0,1)).all():raise ValueError('malformed public legal mask')
 z=z.astype(bool,copy=False)
 if z[:7].any() or not z.any():raise ValueError('empty or preparation legal set in battle')
 wanted=unconstrained_rival(o,c);fire=z&FIRE;legal=np.flatnonzero(fire if fire.any() else z&~FIRE)
 if not len(legal):raise RuntimeError('no valid response')
 k=min((int(k) for k in legal),key=lambda j:(abs(ACTIONS[j].get('move',0)-wanted.get('move',0))+abs(ACTIONS[j].get('turn',0)-wanted.get('turn',0)),j))
 assert z[k] and bool(ACTIONS[k]['fire'])==bool(fire.any());return dict(ACTIONS[k])
