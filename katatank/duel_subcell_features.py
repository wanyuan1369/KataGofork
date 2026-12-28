"""Experimental 2P projection: public relative pose and closest sprite slots.
Preserves existing tensor dimensions and original network architecture; new
semantic schema is explicitly incompatible with old checkpoint feature IDs.
No hidden state. 12 nearest projectile tuples are a bounded summary, not an
injective representation of arbitrary dense projectile fields.
"""
import math
import numpy as np
def augment(o,global_input):
    if len(o['players'])!=2:return global_input
    me=o['self'];other=next(p for p in o['players'] if p['id']!=me['id']);x,y,a=me['x'],me['y'],me['angle'];ca,sa=math.cos(a),math.sin(a)
    def rotate(dx,dy):return ca*dx+sa*dy,ca*dy-sa*dx
    def mag(v):return max(-4.,min(4.,v/128.))
    g=global_input.copy()
    dx,dy=rotate(other['x']-x,other['y']-y);alpha=other['angle']-a
    # Four previously-zero own-player slots. Existing exact global pose stays.
    for k,v in zip((28,31,32,33),(mag(dx),mag(dy),math.sin(alpha),math.cos(alpha))):g[k]=v
    # The four unused player blocks in 2P hold up to 12 closest projectile
    # entries: presence, owner sign, x/y in own frame, vx/vy, public age.
    off=16+2*21
    def key(b):
        return ((b['x']-x)**2+(b['y']-y)**2,b['ownerId']!=me['id'],b['x'],b['y'],b['vx'],b['vy'],b['age'])
    for j,b in enumerate(sorted(o['bullets'],key=key)[:12]):
        px,py=rotate(b['x']-x,b['y']-y);vx,vy=rotate(b['vx'],b['vy'])
        g[off+j*7:off+(j+1)*7]=(1.,1. if b['ownerId']==me['id'] else -1.,mag(px),mag(py),vx/250.,vy/250.,b['age']/10.)
    if not np.isfinite(g).all():raise ValueError('nonfinite supplemental features')
    return g
