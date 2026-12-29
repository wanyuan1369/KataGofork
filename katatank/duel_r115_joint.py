"""True full joint search, all legal preparation actions, two new geometry plans."""
from katatank.duel_integrated_selfplay import *
import os,sys
BASE=Path(os.environ.get('KATATANK_RESEARCH_ROOT','.')).resolve()
CK=BASE/'R107/private/r71-isolated-lineage/711228-init.ckpt'
def plans():
    res=[]
    for i,(width,height,d,cover,theta) in enumerate(((317,347,58,False,.06),(419,379,104,True,-.12))):
        p=plan(i);cx,cy=width/2,height/2
        m=dict(width=width,height=height,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(width,0),(width,height),(0,height)]])
        if cover:m['walls']=[dict(x1=cx-42,y1=cy+58,x2=cx+65,y2=cy+58,border=False)]
        import math
        dx,dy=math.cos(theta)*d/2,math.sin(theta)*d/2
        p.update(map=m,spawns=[dict(x=cx-dx,y=cy-dy,angle=theta),dict(x=cx+dx,y=cy+dy,angle=theta+math.pi)],seed=1153801+579*i,root_seeds=[1157001+2*i,1157002+2*i],action_seeds=[1158101+2*i,1158102+2*i],budget=16,depth=2,scope='new own compact maps; full natural maxTick7200; true simultaneous from prep; original int16/LCB; original root noise and fixed .15 behavior temp, no Baby')
        res.append(p)
    return res
def run(i):
    out=BASE/'r115-joint'/str(i);out.mkdir(exist_ok=False,parents=True)
    p=plans()[i];(out/'preregister.json').write_text(json.dumps(p,indent=2))
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    e=NetworkEvaluator(load_checkpoint(CK).model.eval())
    assert e.fingerprint=='db4876713795a7196eab5df78e99fa586ab5e4774b7feeb248fb59cf6205c0c5'
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
        collect(p,e,g,libs,lib,out);data=read_verified(out,lib);td=targets(build_td(d),data,361)
        np.save(out/'td.npy',td,allow_pickle=False)
        tr=json.loads((out/'trace.json').read_text());times=[x['actual_joint_ms'] for x in tr['root_trace']]
        (out/'report.json').write_text(json.dumps(dict(rows=len(td),ticks=int(data['end_tick']),points=data['terminal_points'].tolist(),prep_choices=data['chosen'][data['prep']].tolist(),root_times_over100=sum(x>100 for x in times),peak_ms=max(times),sha256={n:sha((out/n).read_bytes()) for n in ('trace.json','learner-view.npz','td.npy')}),indent=2))
if __name__=='__main__':run(int(sys.argv[1]))
