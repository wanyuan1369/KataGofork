"""New independently authored four-map paired local developer transfer, no retune."""
from katatank.duel_r124_schedule import *
from katatank.duel_r118_joint import native_sha
import re
BASEOUT=OUT;TRANSFER=BASE/'r124-transfer'
def models():
    r=read(BASEOUT/'train-report.json')
    assert r['trained_sha']==digest(BASEOUT/'trained.ckpt')
    w=read(OLD/'pvt/report.json');assert w['trained_sha']==digest(OLD/'pvt/trained.ckpt')
    return {'warm':(OLD/'pvt/trained.ckpt',w['trained_sha'],w['final_fp'],False),'no-warm':(BASEOUT/'trained.ckpt',r['trained_sha'],r['final_fp'],True)}
def register():
    TRANSFER.mkdir(exist_ok=False)
    prior=read(OLD/'registration.json')
    known={z['map_sha'] for z in prior['corpus']}|{z['map_sha256'] for z in read(OLD/'holdouts.json')}
    # Compare only public/preregistered developer metadata, not any sealed blind maps.
    meta={}
    for p in [BASE/'r115-joint/registration.json',BASE/'r118-joint/registration.json',BASE/'r116-active-course/registration.json',BASE/'r117-type-course/registration.json',BASE/'r123-diverse/registration.json']:
        if p.is_file():
            known.update(re.findall(r'[0-9a-f]{64}',p.read_text()));meta[str(p.relative_to(BASE))]=digest(p)
    known.update(re.findall(r'[0-9a-f]{64}',(OLD/'registration.json').read_text()))
    rng=np.random.default_rng(1249083);rows=[]
    # Geometry is newly generated, separate maps from the R119 control or training.
    for i,(w,h,d,cover) in enumerate([(691,497,90,False),(733,526,138,True),(781,561,178,False),(823,598,238,True)]):
        cx,cy=w/2,h/2;theta=float(rng.uniform(-1.3,1.3));u,v=math.cos(theta),math.sin(theta)
        poly=[(0,0),(w,0),(w,h),(0,h)]
        walls=[dict(x1=x,y1=y,x2=xx,y2=yy,border=True) for (x,y),(xx,yy) in zip(poly,poly[1:]+poly[:1])]
        if cover:
            for sign in [-1,1]:
                x=cx-v*sign*(62+i*5);y=cy+u*sign*(62+i*5)
                walls.append(dict(x1=x-u*39,y1=y-v*39,x2=x+u*39,y2=y+v*39,border=False))
        mp=dict(width=w,height=h,walls=walls,nodes=[],outline=[dict(x=x,y=y) for x,y in poly])
        angles=((-0.67,0.45),(0.52,-0.7),(-0.35,0.65),(0.8,-0.88))[i]
        spawns=[dict(x=cx-u*d/2,y=cy-v*d/2,angle=theta+angles[0]),dict(x=cx+u*d/2,y=cy+v*d/2,angle=theta+math.pi+angles[1])]
        g=geom(mp);assert g not in known;known.add(g)
        rows.append(dict(index=i,map=mp,map_sha256=g,spawns=spawns,seed=int(rng.integers(1,2**31)),stratum=dict(distance=d,cover=cover)))
    dump(TRANSFER/'maps.json',rows)
    dump(TRANSFER/'registration.json',dict(source=identity(),map_sha=digest(TRANSFER/'maps.json'),model_info={k:[s,fp,nw] for k,(p,s,fp,nw) in models().items()},prior_train_report_sha=digest(BASEOUT/'train-report.json'),prior_eval_report_sha=digest(BASEOUT/'eval-report.json'),r119_registration_sha=digest(OLD/'registration.json'),known_developer_metadata_hashes=meta,rival=RESPONSE_ID,scope='new independent authored geometry; 4 maps, both seats, two exact frozen models, 16 paired complete natural terminal games; public own safe rival, no Baby, no official, no blind promotion or tuning'))
def run():
    r=read(TRANSFER/'registration.json');assert r['source']==identity() and r['map_sha']==digest(TRANSFER/'maps.json') and r['model_info']=={k:[s,fp,nw] for k,(p,s,fp,nw) in models().items()}
    maps=read(TRANSFER/'maps.json');compiler();facts={}
    with tempfile.TemporaryDirectory() as tmp:
        o=Oracle(tmp)
        for arm,(p,h,fp,nw) in models().items():
            t=load_checkpoint(p,expected_file_sha256=h,expected_no_lr_warmup=nw);m=t.model.eval();assert model_fingerprint(m)==fp
            out=TRANSFER/arm;out.mkdir();facts[arm]=[]
            for row in maps:
                for seat in (0,1):
                    key=f"{row['index']}-{seat}";stat,tape,funnel=matchup(row,seat,m,o)
                    dump(out/(key+'-tape.json'),tape);dump(out/(key+'-funnel.json'),funnel)
                    a=arena(row);pre=None
                    for (tick,acts),rec in zip(tape,funnel,strict=True):
                        assert a.tick==tick==rec['tick']
                        if tick==60:pre=[float(t.hp) for t in a.match.S.tanks[:2]]
                        a.advance(acts);assert native_sha(a)==rec['after_sha']
                    assert a.terminal and native_sha(a)==stat['terminal_sha'];score,ranks=a.scores();assert score[seat]==stat['score']
                    stat.update(source=identity(),model_sha=h,model_fp=fp,tape_sha=digest(out/(key+'-tape.json')),funnel_sha=digest(out/(key+'-funnel.json')),prep_hp=pre,final_hp=[float(t.hp) for t in a.match.S.tanks[:2]],ranks=ranks)
                    dump(out/(key+'-result.json'),stat);facts[arm].append(stat)
                    print(arm,key,stat['score'],stat['hits'],stat['first_damage'],stat['final_hp'],stat['valid'],flush=True)
    summ={}
    for arm,fs in facts.items():
        summ[arm]=dict(games=len(fs),valid=sum(x['valid'] for x in fs),wins=sum(x['valid'] and x['score']==100 for x in fs),losses=sum(x['valid'] and x['score']==0 for x in fs),draws=sum(x['valid'] and x['score']==50 for x in fs),hits=sum(x['hits'] for x in fs),shots=sum(x['shots'] for x in fs),self_hits=sum(x['self_hits'] for x in fs),pre_damage_windows=sum(x['pre_damage_windows'] for x in fs),double_death_wins=sum(x['valid'] and x['score']==100 and x['final_hp']==[0.,0.] for x in fs),survivor_wins=sum(x['valid'] and x['score']==100 and x['final_hp'][x['seat']]>0 for x in fs),first_damage_ticks=[x['first_damage'] for x in fs],timeout_games=sum(not x['valid'] for x in fs),actor_peak_ms=max(x['peak_actor_rival'][0] for x in fs))
    dump(TRANSFER/'report.json',dict(source=identity(),registration_sha=digest(TRANSFER/'registration.json'),summary=summ,facts=facts,scope='new fixed authored developer maps, not blind or external rival, no selection'))
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    {'register':register,'run':run}[sys.argv[1]]()
