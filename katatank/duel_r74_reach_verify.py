import collections,gzip,hashlib,json,sys,tempfile
from pathlib import Path
import numpy as np
from katatank.duel_r74_reach_compare import (read,put,sha,H,jd,initial,native,encode,FIRE,ACTIONS,rival,Oracle,physics,identity,rank,ARMS)
out=Path(sys.argv[1]);reg=read(out/'registration.json');assert identity()==reg['source'];rows=[]
with tempfile.TemporaryDirectory() as tmp:
 orc=Oracle(tmp)
 for r in reg['maps']:
  for seat in (0,1):
   folder=out/f"{r['index']}-{seat}"
   b=read(folder/'baseline.json');rootinfos=read(folder/'roots.json');facts=read(folder/'report.json');assert facts['baseline_sha']==sha(folder/'baseline.json') and facts['roots_sha']==sha(folder/'roots.json')
   for ri in rootinfos:
    tick=ri['tick'];root=initial(r);prefix=[x for x in b['tape'] if x[0]<tick]
    for t,ac in prefix:assert root.tick==t;root.advance(ac)
    assert native(root)==ri['root_sha'] and H(jd(prefix).encode())==ri['prefix_sha']
    assert H(b''.join(np.asarray(x).tobytes() for s in (0,1) for x in encode(root,s)))==ri['feature_sha']
    for arm in ARMS:
     d=folder/f'{tick}-{arm}';stat=read(d/'report.json');assert stat['trace_sha']==sha(d/'trace.json.gz')
     z=json.loads(gzip.decompress((d/'trace.json.gz').read_bytes()));actual=z['actual'];ar=root.clone();own_damage=[];hits=[];selfhits=[];windows=[];emitted=0;tree=z['tree'];nodes=0
     def check(a,x):
      assert a.tick==x['tick']
      if 'parent_sha' in x:assert native(a)==x['parent_sha']
      ac=x['actual_joint'];ids=np.flatnonzero(encode(a,seat)[2]).tolist();fi=[j for j in ids if FIRE[j]]
      assert x['chosen'] in ids and ACTIONS[x['chosen']]==ac[seat] and fi==x['legal_fire_ids']
      if 'legal_ids' in x:assert ids==x['legal_ids']
      assert ac[1-seat]==rival(*a.observation(1-seat))
      assert bool(ac[seat]['fire'])==x['request'];before=a.match.S.tanks[seat].hp;storm=a.match.S.stormHits[seat]
      if x['request']:
       cl=a.clone();clock,n=physics(cl,ac,seat);assert clock==x['clock'] and n==x['emitted']
      else:assert x['emitted']==0
      ev=orc.step(a,ac);assert ev==x['events'] and native(a)==x['after_state_sha']
      if x['request']:assert cl.native_state_bytes()==a.native_state_bytes()
      hurt=any(v['victim']==seat for v in ev) or a.match.S.tanks[seat].hp<before or a.match.S.stormHits[seat]>storm
      if 'injured' in x:assert x['injured']==hurt
      return hurt,ev
     for i,x in enumerate(actual):
      if x['legal_fire_ids']:windows.append(x['tick'])
      hurt,ev=check(ar,x)
      if hurt:
       assert i==len(actual)-1
       own_damage.extend(v['tick'] for v in ev if v['victim']==seat)
       if not own_damage:own_damage.append(x['tick'])
      hits.extend(v['tick'] for v in ev if v['owner']==seat and v['victim']!=seat)
      selfhits.extend(v['tick'] for v in ev if v['owner']==seat and v['victim']==seat);emitted+=x['emitted']
     assert native(ar)==stat['end_sha'] and emitted==stat['emitted'] and len(hits)==stat['hits'] and len(selfhits)==stat['self_hits']
     if arm=='beam':
      parents={():root.clone()};groups=collections.defaultdict(list)
      for x in tree['edges']:
       p=tuple(x['parent_seq']);assert p in parents;child=parents[p].clone();hurt,_=check(child,x);seq=p+(x['chosen'],);assert seq not in parents
       parents[seq]=child;groups[p].append(x['chosen']);nodes+=1
      expected=[]
      for ly in tree['layers']:
       for pa in ly['parents']:
        p=tuple(pa['seq']);assert pa['parent_sha']==native(parents[p]);assert pa['legal_ids']==np.flatnonzero(encode(parents[p],seat)[2]).tolist()
        assert groups[p]==pa['legal_ids'] or stat['cap_hit'];expected.append(p)
       for ss in ly['retained']:assert tuple(ss) in parents
      assert set(groups)==set(expected) and nodes==stat['nodes'] and stat['pruned']==sum(ly['pruned'] for ly in tree['layers'])
     else:
      assert stat['own_labels_sha']==sha(d/'own-labels.npz')
      with np.load(d/'own-labels.npz') as data:
       assert len(actual)==len(data['chosen']) and data['chosen'].tolist()==[x['chosen'] for x in actual]
       for i,x in enumerate(actual):
        assert bool(data['legal'][i,x['chosen']]) and np.flatnonzero(data['legal'][i]&FIRE).tolist()==x['legal_fire_ids']
        assert int(np.sum(data['search_visits'][i]))==stat['budget']
     rows.append(dict(map=r['map_sha'],seat=seat,tick=tick,arm=arm,root_fire=ri['fireids'],windows=windows,hits=hits,selfhits=selfhits,first_own_damage=min(own_damage,default=None),strict_hit_before_damage=bool(hits) and (not own_damage or min(hits)<min(own_damage)),emitted=emitted,steps=len(actual),nodes_verified=nodes,stop=stat['stop_reason'],trace_sha=stat['trace_sha']))
agg={}
for arm in ARMS:
 rr=[x for x in rows if x['arm']==arm];agg[arm]=dict(roots=len(rr),roots_with_window=sum(bool(x['windows']) for x in rr),strict_preinjury_hit_roots=sum(x['strict_hit_before_damage'] for x in rr),steps=sum(x['steps'] for x in rr),verified_edges=sum(x['nodes_verified'] for x in rr),emitted=sum(x['emitted'] for x in rr),hits=sum(len(x['hits']) for x in rr),selfhits=sum(len(x['selfhits']) for x in rr))
put(out/'independent-replay.json',dict(registration_sha=sha(out/'registration.json'),rows=rows,aggregate=agg,scope='Independent chosen path and all beam edge replay, original state, actual public masks/rival and event/emission; MCTS label legality & total search visits checked but no full tree rerun. Physical owner hit before injury compared on original C event tick, simultaneous excluded. No deployment claims.'))
print(agg,flush=True)
