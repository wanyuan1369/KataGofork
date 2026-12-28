"""Extract the local game's actual parameters; no server parity assertion."""
import ast,hashlib,json,re,zipfile
from katatank.referee_build import ARCHIVE,ARCHIVE_SHA,SOURCE_SHA,checked,load
def read():
    checked(ARCHIVE.read_bytes(),ARCHIVE_SHA)
    with zipfile.ZipFile(ARCHIVE) as z:
        c=checked(z.read('referee.c'),SOURCE_SHA['referee.c']).decode()
        py=checked(z.read('referee.py'),SOURCE_SHA['referee.py']).decode()
    value=lambda pat:re.search(pat,c).group(1)
    t=load().TANK_TYPES
    radii=value(r'return tt == 4 \? ([\d.]+ : [\d.]+);')
    body=value(r'static int bounce_limit_of\(int tt\) \{([^}]+)\}')
    # Pin order and fail closed if source no longer uses the documented model.
    order=['/* 1) Tank turn & movement','push_tanks(S);','/* 2) Firing','/* 3) Step bullets','int grace = (b->bounces == 0','/* Apply accumulated bullet damage','/* Advance clock','/* 6) Eliminations']
    offsets=[c.index(k) for k in order]
    if offsets!=sorted(offsets):raise ValueError('physics ordering changed')
    conf=dict(referee_archive=ARCHIVE_SHA,files=SOURCE_SHA,scope='offline calibrated tank game; server version unverified',fps=60,hz=15,decision_frames=4,bullet_life_seconds=float(value(r'#define LIFE ([\d.]+)')),self_grace_seconds=float(value(r'#define SELF_GRACE ([\d.]+)')),tank_radius=float(value(r'#define TR ([\d.]+)')),muzzle_offset=float(value(r'#define MUZZLE ([\d.]+)')),cooldown_frames=int(value(r'tk->cooldown = (\d+);')),bullet_radius_c=radii,bounce_limit_function=body.strip(),types={k:{s:v for s,v in val.items() if s in ('moveSpeed','turnSpeed','bulletSpeed','bulletRadius','maxBullets','maxHp')} for k,val in t.items()},collision_order=order,zone=dict(start_s=20,hold_start_s=90,hold_end_s=110,end_s=120,hold_area_ratio=.1,final_area_ratio=0.,damage_period_frames=60))
    critical=('width','height')
    anchors=['stormStart=20.0, stormHoldStart=90.0, stormHoldEnd=110.0, stormEnd=120.0','stormHoldAreaRatio=0.1, stormFinalAreaRatio=0.0','physicsHz=60, decisionHz=15','decisionTimeoutMs=100']
    if any(x not in py for x in anchors) or 'step_n_frames' not in c:raise ValueError('referee configuration changed')
    return conf
if __name__=='__main__':print(json.dumps(read(),indent=2))
