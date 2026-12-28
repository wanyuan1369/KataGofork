"""Offline read-only game attribution. No policy consumes these values."""
import argparse,collections,hashlib,json,tempfile
from pathlib import Path
from katatank.duel_event_oracle import Oracle
from katatank.duel_2p_train import load_maps,new_arena
from katatank.duel_provenance import setup_id
def main():
 ap=argparse.ArgumentParser(__doc__);ap.add_argument('--maps',required=True);ap.add_argument('--log',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
 log=Path(args.log);out=Path(args.out);maps=dict(load_maps(args.maps))
 h=lambda b:hashlib.sha256(b).hexdigest()
 with tempfile.TemporaryDirectory() as tmp:
  oracle=Oracle(tmp);facts=[]
  for line in log.read_text().splitlines():
     z=json.loads(line);g=z['map_sha256'];seat=z['seat'];row=maps[g];assert z['setup_sha256']==setup_id(row)
     f=dict(map=g,seat=seat,outcome=z['outcome'],tick=z['tick'])
     if z.get('invalid'):f['invalid']=z['invalid'];facts.append(f);continue
     file=(log.parent/(log.name+'.tapes')/(g+'-'+str(seat)+'.json'));b=file.read_bytes();assert h(b)==z['tape_file_sha256'];tape=json.loads(b);a=new_arena(row)
     events=[];prev=None;stationary=near=0;enemyfire=ownreq=0;first_req=None;first_enemy_req=None
     for tick,acts in tape:
         assert a.tick==tick
         if tick>=60:
             s=a.match.S;me=s.tanks[seat];e=s.tanks[1-seat];dist=((me.x-e.x)**2+(me.y-e.y)**2)**.5
             near+=int(dist<=96)
             if prev:stationary+=int((me.x-prev[0])**2+(me.y-prev[1])**2<.25)
             prev=(me.x,me.y)
             if acts[seat].get('fire',False):
                 ownreq+=1
                 if first_req is None:first_req=tick
             if acts[1-seat].get('fire',False):
                 enemyfire+=1
                 if first_enemy_req is None:first_enemy_req=tick
         events+=oracle.step(a,acts)
     raw,c=a.native_state_bytes();assert a.terminal and h(raw+bytes(c))==z['terminal_state_sha256'];s=a.match.S
     enemy=[v for v in events if v['owner']==1-seat and v['victim']==seat];outgoing=[v for v in events if v['owner']==seat and v['victim']!=seat]
     incoming=[v['tick'] for v in enemy];outticks=[v['tick'] for v in outgoing];f.update(own_final_hp=s.tanks[seat].hp,other_final_hp=s.tanks[1-seat].hp,final_score=z['scores'][seat],self_fatal=s.shooter[seat]==seat+1,enemy_fatal=s.shooter[seat]==2-seat,own_storm=int(s.stormHits[seat]),other_storm=int(s.stormHits[1-seat]),own_req=ownreq,first_own_req=first_req,opp_req=enemyfire,first_opp_req=first_enemy_req,near_steps=near,stationary_steps=stationary,received=enemy,inflicted=outgoing,own_first=(outticks and (not incoming or min(outticks)<min(incoming))) or False,first_damage_tick=min(incoming,default=None),first_hit_tick=min(outticks,default=None))
     facts.append(f)
  val=[f for f in facts if 'invalid' not in f];en=[e for f in val for e in f['received']];hi=[e for f in val for e in f['inflicted']]
  result=dict(source_result_sha256=h(log.read_bytes()),scope='diagnostic only / exact supplied local C equality after every action',summary=dict(valid=len(val),wins=sum(f['outcome']=='win' for f in val),direct_enemy_hits=sum(e['bounces_before_damage']==0 for e in en),bounced_enemy_hits=sum(e['bounces_before_damage']>0 for e in en),incoming_hit_events=len(en),offense_hit_events=len(hi),own_storm_hits=sum(f['own_storm'] for f in val),deaths_credited_enemy=sum(f['enemy_fatal'] for f in val),own_scored_first=sum(bool(f['own_first']) for f in val),received_before_first_shot_or_no_request=sum(f['first_damage_tick'] is not None and (f['first_own_req'] is None or f['first_damage_tick']<f['first_own_req']) for f in val),alive_enemy_hp_hist=dict(collections.Counter(f['other_final_hp'] for f in val))),details=facts)
  with out.open('x') as o:json.dump(result,o,indent=2)
  print(result['summary'])

if __name__=='__main__':main()
