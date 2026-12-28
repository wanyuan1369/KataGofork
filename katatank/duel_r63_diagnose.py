"""Exact first injury windows for valid registered matches, no imitation."""
import argparse,json,hashlib,tempfile
from pathlib import Path
from katatank.duel_2p_pool import load_maps,new_arena
from katatank.duel_event_oracle import Oracle
def main(a):
    maps=dict(load_maps(a.maps));root=Path(a.root);out={}
    with tempfile.TemporaryDirectory() as temp:
        oracle=Oracle(temp)
        for arm in ('raw','processed'):
            rows=[]
            for z in map(json.loads,open(root/(arm+'.jsonl'))):
                if z['outcome']=='invalid':
                    rows.append(dict(map=z['map_sha256'],seat=z['seat'],valid=False,invalid=z['invalid']));continue
                seat=z['seat'];p=root/(arm+'.jsonl.tapes')/(z['map_sha256']+'-'+str(seat)+'.json');b=p.read_bytes()
                if hashlib.sha256(b).hexdigest()!=z['tape_file_sha256']:raise ValueError('tape_sha')
                tape=json.loads(b);ar=new_arena(maps[z['map_sha256']]);events=[];windows=[]
                for tick,acts in tape:
                    if ar.tick!=tick:raise ValueError('time')
                    o,c=ar.observation(seat);m=o['self'];e=next(x for x in o['players'] if x['id']!=m['id'])
                    windows.append(dict(tick=tick,observation=o,own_action=acts[seat]))
                    new=oracle.step(ar,acts);events.extend(new)
                raw,ch=ar.native_state_bytes()
                if not ar.terminal or hashlib.sha256(raw+bytes(ch)).hexdigest()!=z['terminal_state_sha256']:raise ValueError('terminal')
                enemy=[e for e in events if e['owner']!=seat and e['victim']==seat];own=[e for e in events if e['owner']==seat and e['victim']!=seat];selfhit=[e for e in events if e['owner']==seat and e['victim']==seat]
                fe=min((x['tick'] for x in enemy),default=None);fo=min((x['tick'] for x in own),default=None);edge=(fe//4)*4 if fe is not None else -1
                before=[w for w in windows if edge-44<=w['tick']<=edge]
                rows.append(dict(map=z['map_sha256'],seat=seat,valid=True,enemy_damage=len(enemy),own_damage=len(own),self_damage=len(selfhit),enemy_first=fe,own_first=fo,first_damage_was_enemy=fe is not None and (fo is None or fe<fo),terminal_tick=ar.tick,own_hp=int(ar.match.S.tanks[seat].hp),enemy_hp=int(ar.match.S.tanks[1-seat].hp),storm=list(ar.match.S.stormHits[:2]),events=events,first_damage_window=before))
            valid=[r for r in rows if r['valid']]
            out[arm]=dict(valid=len(valid),own_damage=sum(r['own_damage'] for r in valid),enemy_damage=sum(r['enemy_damage'] for r in valid),self_damage=sum(r['self_damage'] for r in valid),first_enemy=sum(r['first_damage_was_enemy'] for r in valid),any_enemy_damage=sum(r['enemy_first'] is not None for r in valid),rows=rows)
    Path(a.out).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('maps','root','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
