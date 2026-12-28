"""OFFLINE REPLAY ONLY: observe exact damage events inside a verified C referee.
Two builds: untouched canonical C and trace-only probe; require byte-identical
full game states after each decision. Never import this module in a policy.
"""
import argparse,ctypes as C,hashlib,json,subprocess,tempfile,zipfile
from pathlib import Path
from katatank.referee_build import ARCHIVE,ARCHIVE_SHA,SOURCE_SHA,checked,load
from katatank.native_arena import action
class Oracle:
    def __init__(self,tmp):
        checked(ARCHIVE.read_bytes(),ARCHIVE_SHA)
        with zipfile.ZipFile(ARCHIVE) as z:s=checked(z.read('referee.c'),SOURCE_SHA['referee.c']).decode()
        anchor='            int prev_hp = S->tanks[hit_victim].hp - pending_dmg[hit_victim];'
        if s.count(anchor)!=1:raise ValueError('unexpected source boundary')
        pre='static int en; static int ev[64][6];\nint kt_events(void){return en;}\nint kt_field(int i,int j){return ev[i][j];}\nvoid kt_reset_events(void){en=0;}\n'
        code='            if(en<64){int *v=ev[en];v[0]=S->tick;v[1]=b->id;v[2]=b->owner;v[3]=hit_victim;v[4]=b->bounces;v[5]=S->tanks[hit_victim].hp-pending_dmg[hit_victim];} en++;\n'
        tmp=Path(tmp);p=tmp/'events.c';p.write_text(pre+s.replace(anchor,code+anchor));dll=tmp/'events.so';subprocess.run(['gcc','-O3','-fPIC','-shared',str(p),'-lm','-o',str(dll)],check=True);self.lib=C.CDLL(str(dll))
        self.lib.step_n_frames.argtypes=[C.POINTER(load().CMatchState),C.c_int]
    def step(self,a,acts):
        if a.tick<60:
            a.advance(acts);return []
        shadow=a.clone();s=shadow.match.S
        for i,raw in enumerate(acts):
            cmd=action(raw);t=s.tanks[i];t.mv,t.tn,t.fire=cmd['move'],cmd['turn'],int(cmd['fire'])
        self.lib.kt_reset_events();self.lib.step_n_frames(C.byref(s),4)
        a.advance(acts)
        if shadow.native_state_bytes()!=a.native_state_bytes():raise RuntimeError('instrumented state differs')
        n=self.lib.kt_events()
        if not 0<=n<=64:raise RuntimeError('event overflow')
        keys=('tick','projectile_id','owner','victim','bounces_before_damage','hp_before_damage')
        return [dict(zip(keys,[self.lib.kt_field(i,j) for j in range(6)])) for i in range(n)]
def main():
    from katatank.duel_2p_train import load_maps,new_arena
    p=argparse.ArgumentParser();p.add_argument('--maps',required=True);p.add_argument('--run',required=True);args=p.parse_args()
    maps=dict(load_maps(args.maps));d=Path(args.run);results=[]
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(tmp)
        for e in json.loads((d/'report.json').read_text())['matches']:
            paths=[p for p in d.glob('*-*.json') if hashlib.sha256(p.read_bytes()).hexdigest()==e['tape_sha256']]
            if len(paths)!=1:raise ValueError('wrong tape')
            rec=json.loads(paths[0].read_text());a=new_arena(maps[e['map_sha256']]);events=[]
            for tick,acts in rec['tape']:
                if a.tick!=tick:raise ValueError('sequence')
                events+=oracle.step(a,acts)
            raw,changes=a.native_state_bytes()
            if not a.terminal or hashlib.sha256(raw+bytes(changes)).hexdigest()!=rec['match']['terminal_state_sha256']:raise ValueError('terminal state')
            results.append(dict(seat=e['seat'],map=e['map_sha256'],events=events,storm=list(a.match.S.stormHits[:2])))
    print(json.dumps(dict(referee_c_sha256=SOURCE_SHA['referee.c'],diagnostic_only=True,matches=results),indent=2))
if __name__=='__main__':main()
