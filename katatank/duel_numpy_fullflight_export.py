"""Local Linux x86-64 research artifact: prebuild pinned virtual referee
witness off-line, embed its ELF and exact public template. No runtime compiler,
no opponent code. Website/library/ABI/resource acceptance not inferred.
"""
import argparse,ast,base64,hashlib,json,os,platform,textwrap,zipfile
from pathlib import Path
from katatank.duel_numpy_export_probe import sources,export,HEADER
from katatank.referee_build import ARCHIVE,ARCHIVE_SHA,SOURCE_SHA,checked
from katatank.duel_flight_oracle import compiler
WEIGHT='d51017619704236a5b78a80ece8188a45e739625f1c0178852c9309317398b6a'
def sha(b):return hashlib.sha256(b).hexdigest()
def public():
    checked(ARCHIVE.read_bytes(),ARCHIVE_SHA)
    with zipfile.ZipFile(ARCHIVE) as z:raw=checked(z.read('referee.py'),SOURCE_SHA['referee.py'])
    text=raw.decode();tree=ast.parse(text)
    defs={}
    for n in tree.body:
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name):defs[n.targets[0].id]=ast.get_source_segment(text,n)
        if isinstance(n,ast.ClassDef):defs[n.name]=n
    core='\n'.join(defs[k] for k in ('MAX_TANKS','MAX_BULLETS','MAX_WALLS','MAX_OUTLINE','TYPE_NAMES_ORDER','TYPE_IDX','TANK_TYPES'))
    core=core.replace('TANK_TYPES','_VENDOR_TYPES')+'\nfor _k,_v in _VENDOR_TYPES.items(): _v["turnSpeed"]=3.0*_v["moveSpeed"]/120.0\n'
    structs='\n'.join(ast.get_source_segment(text,defs[k]) for k in ('CWall','CZoneEdge','CTank','CBullet','CMatchState'))
    init=next(n for n in defs['LocalMatch'].body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    # Exact pinned initialization only; original accepts agent paths but no path
    # reaches this synthetic template. No original agent loader is bundled.
    init=ast.get_source_segment(text,init).replace('TANK_TYPES','_VENDOR_TYPES')
    clazz='class _LocalTemplate:\n'+textwrap.indent(textwrap.dedent(init),'    ')
    so=Path(compiler()._name).read_bytes()
    load='''\nimport ctypes,platform,tempfile,os,random,json
from functools import lru_cache
C=ctypes
if platform.system()!='Linux' or platform.machine()!='x86_64':raise RuntimeError('unsupported native witness ABI')
def load_fresh_agent(path):raise ValueError('external agent loading forbidden')
_ELF=base64.b85decode('''+repr(base64.b85encode(so))+''')
if hashlib.sha256(_ELF).hexdigest()!='''+repr(sha(so))+''':raise ValueError('witness checksum')
with tempfile.NamedTemporaryFile(prefix='kt-local-game-witness-',suffix='.so') as _f:
 _f.write(_ELF);_f.flush();_lib=C.CDLL(_f.name)
del _ELF
_lib.kt_witness.argtypes=[C.POINTER(CMatchState),C.c_double,C.c_double,C.c_double,C.POINTER(C.c_double),C.c_int,C.POINTER(C.c_int)]
_lib.kt_witness.restype=C.c_int
@lru_cache(maxsize=16)
def template(map_json,tank_type):
 m=json.loads(map_json);x,y=m['width']/2,m['height']/2
 if len(m['walls'])>MAX_WALLS or not 3<=len(m['outline'])<=MAX_OUTLINE:raise ValueError('map exceeds native limits')
 a=_LocalTemplate(m,[dict(x=x,y=y,angle=0),dict(x=x+80,y=y,angle=0)],[None,None],[tank_type,'scout'],seed=0)
 return bytes(a.S)
'''
    flight=sources('katatank/duel_flight_oracle.py',['full_flight']).replace('R=load();s=R.CMatchState','s=CMatchState').replace('compiler().kt_witness','_lib.kt_witness')
    enc=sources('katatank/nn_features.py',['POS_LEN','SPATIAL','TANK_FIELDS','GLOBAL','ACTIONS','ACTION_COUNT','_encode_legacy_public'])
    old='def _encode_legacy_public(obs,configuration,fire_cache=None,*,feature_profile):'
    assert enc.count(old)==1
    enc=enc.replace(old,'def encode_public(obs,configuration,fire_cache=None):')
    start=enc.index('    if not terminal:');end=enc.index('    iy,ix=valid_cell(me["x"],me["y"])',start)
    enc=enc[:start]+'''    if fire_cache is not None:raise ValueError("standalone public only")
    if n!=2:raise ValueError("2P only")
    if not terminal:
        locked=not prep
        live_own=locked and any(b["ownerId"]==me["id"] for b in obs["bullets"])
        if locked:
            gate=certifier(obs,configuration)
        extra=full_flight(obs,configuration)[0] if locked and not live_own else False
        for a in legal_actions(obs):
            if live_own and (a.get("move",0)!=0 or a.get("fire",False)):continue
            if not locked or not a.get("fire",False) or gate(a) or (extra and not a['move'] and not a['turn']):legal[ACTIONS.index(a)]=True
    glob=augment(obs,glob)
'''+enc[end:]
    return '\n'.join([core,structs,clazz,load,sources('katatank/contract.py',['TANK_TYPES','PLAYER_COUNTS','BATTLE_ACTIONS','legal_actions']),sources('katatank/duel_safe_fire.py',['point_segment']),sources('katatank/duel_forward_cert.py',['EPS','zone_scale','clipdist','certifier','_make']),flight,sources('katatank/duel_subcell_features.py',['augment']),enc]),sha(so)
def run(cp,out):
    if os.environ.get('KATATANK_FEATURE_PROFILE')!='subcell-v2' or sha(Path(cp).read_bytes())!=WEIGHT or platform.machine()!='x86_64':raise ValueError('exact frozen source/weight/ABI required')
    s,elf=public()
    # struct definitions need ctypes before load fragment
    h=HEADER+'\nimport ctypes\n'
    r=export(cp,out,encoder_source=s,header=h)
    runtime=Path(out).read_text()
    assert 'subprocess' not in runtime and 'torch.' not in runtime and 'gcc' not in runtime
    return dict(r,schema='numpy-2p-v2-full-flight-native-local-v1',profile='locked-flight-2p-v3',feature_schema='katatank-public-subcell-v2',elf_sha256=elf,limitations='NumPy primary policy and exact original local public witness in precompiled native ELF; no torch value/training, no website equivalence or strength claim',scope='local offline proof only; native loading/website allowance not verified; runtime compiler absent')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('checkpoint','out','report'):p.add_argument('--'+k,required=True)
    a=p.parse_args()
    if Path(a.out).exists() or Path(a.report).exists():raise ValueError('immutable')
    Path(a.report).write_text(json.dumps(run(a.checkpoint,a.out),indent=2))
