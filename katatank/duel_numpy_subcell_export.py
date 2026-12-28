"""Offline exporter for a deliberately narrower NO-RUNTIME-BUILD public profile.
Not identical to the full-flight V3 teacher. Identical feature semantics, short
certificate and owned-projectile lock; only the long certificate is removed.
"""
import argparse,ast,hashlib,json,os
from pathlib import Path
from katatank.duel_numpy_export_probe import sources,export,HEADER
NAME='subcell-v2-locked-short-only-no-build-2p'
WEIGHT='efb404c9610496ff6cfd044eca9420f4b50a0773957226ced9cb8bbfd9c7d48f'
def public():
 s=sources('katatank/nn_features.py',['POS_LEN','SPATIAL','TANK_FIELDS','GLOBAL','ACTIONS','ACTION_COUNT','encode_public'])
 start=s.index('    if not terminal:');end=s.index('    iy,ix=valid_cell(me["x"],me["y"])',start)
 s=s[:start]+'''    if fire_cache is not None:raise ValueError("standalone public only")
    if n!=2:raise ValueError("2P only")
    if not terminal:
        battle=not prep
        occupied=battle and any(b["ownerId"]==me["id"] for b in obs["bullets"])
        gate=certifier(obs,configuration) if battle and not occupied else None
        for a in legal_actions(obs):
            if occupied and (a.get("move",0)!=0 or a.get("fire",False)):continue
            if a.get("fire",False) and (gate is None or not gate(a)):continue
            legal[ACTIONS.index(a)]=True
    glob=augment(obs,glob)
'''+s[end:]
 return '\n'.join([sources('katatank/contract.py',['TANK_TYPES','PLAYER_COUNTS','BATTLE_ACTIONS','legal_actions']),sources('katatank/duel_safe_fire.py',['point_segment']),sources('katatank/duel_forward_cert.py',['EPS','zone_scale','clipdist','certifier','_make']),sources('katatank/duel_subcell_features.py',['augment']),s])
def run(cp,out):
 if os.environ.get('KATATANK_FEATURE_PROFILE')!='subcell-v2' or hashlib.sha256(Path(cp).read_bytes()).hexdigest()!=WEIGHT:raise ValueError('exact feature schema and frozen model required')
 h=HEADER.replace('Research-only frozen 2P V15 network','Research-only V2-public/short-only-ablation V15 network')
 r=export(cp,out,encoder_source=public(),header=h)
 # Runtime module is transparent, all Python + NumPy; training/export uses Torch.
 runtime=Path(out).read_text()
 im={n.names[0].name.split('.')[0] if isinstance(n,ast.Import) else n.module.split('.')[0] for n in ast.walk(ast.parse(runtime)) if isinstance(n,(ast.Import,ast.ImportFrom))}
 assert im<=set(('numpy','itertools','math','base64','io','hashlib')) and 'subprocess' not in runtime and 'ctypes' not in runtime and 'torch.' not in runtime
 return dict(r,schema='numpy-2p-v2-short-only-no-build-v1',profile=NAME,feature_schema='katatank-public-subcell-v2',training_fire_profile='locked-flight-2p-v3',adds_actor_permissions=False,removed='stationary hypothetical native full_flight certificate only',scope='Different, conservative allowed action set: not certified identical to training, not a release, no strength claim.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);p.add_argument('--report',required=True);a=p.parse_args()
 if Path(a.out).exists() or Path(a.report).exists():raise ValueError('immutable')
 r=run(a.checkpoint,a.out);Path(a.report).write_text(json.dumps(r,indent=2)+'\n')
