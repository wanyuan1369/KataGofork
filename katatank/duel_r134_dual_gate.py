"""Both seats' public safety predicates at first-window interaction landmarks."""
from katatank.duel_r134_causal import *
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    maps=read(R133/'maps.json');graphs=[Graph(q['map']) for q in maps];results=[]
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(tmp)
        for i,seat in ((1,0),(2,1)):
            key=('graph',i,seat)
            with gzip.open(OUT/f'graph-{i}-{seat}.json.gz','rt') as f:old=json.load(f)
            for which in ('contact','route'):
                r=old[which];first=r['first_window'];ticks=set(x for x in (first-12,first-8,first-4,first,first+4,first+8) if x>=60)
                p=R133/'part1'/f'{i}-{seat}-{which}-graph'/'trace.json.gz'
                with gzip.open(p,'rt') as f:t=json.load(f)
                a=arena(maps[i]);events=[];out=[]
                for (tick,acts),q in zip(t['tape'],t['funnel'],strict=True):
                    assert tick==a.tick
                    if tick in ticks:
                        both=[]
                        for j in (seat,1-seat):
                            o,c=a.observation(j);d=policy_detail(o,c,graphs[i],which);d.update(seat=j,actual_action=acts[j],actual_request=bool(acts[j].get('fire')),actual_emitted=q['emitted'][j]);both.append(d)
                        out.append(dict(tick=tick,both=both,events=q['events'],hp_before=q['hp_before'],hp_after=q['hp_after'],state_sha=native_sha(a)))
                    ev=oracle.step(a,acts);assert ev==q['events'] and native_sha(a)==q['after_sha'];events+=ev
                assert a.terminal and events==r['result']['events']
                results.append(dict(map=i,seat=seat,arm=which,first_window=first,roots=out))
    dump(OUT/'both-gates.json',dict(source=identity(),results=results,scope='public dual safety reasons before and after first own window in two actual clean active keys; exact original C replay, no new branch'))
if __name__=='__main__':main()
