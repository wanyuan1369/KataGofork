"""Deterministic public R136 own response, single-seat real original marginal search.
Exact raw command is never rounded into the opponent's 37-dimensional labels.
"""
import hashlib,json,math
from pathlib import Path
import numpy as np
from katatank.duel_r136_raw_rival import choose,RESPONSE_ID
from katatank.duel_r132_route import Graph
from katatank.native_arena import action
from katatank.root_prior_search import RootPriorSimultaneousSearch
from katatank.nn_features import ACTIONS,ACTION_COUNT,encode
from katatank.simultaneous_search import NetworkEvaluator
from katatank.contract import TANK_TYPES
H=lambda b:hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def pubsha(o,c):return H(canon([o,c]).encode())
def native(a):b,c=a.native_state_bytes();return H(b+bytes(c))
RESPONSE_FILES=['duel_r136_raw_rival.py','duel_r133_course.py','duel_r132_route.py','duel_wall_motion_features.py','duel_forward_cert.py','duel_r109_safe_rival.py','nn_features.py','duel_safe_fire.py','duel_flight_oracle.py','duel_subcell_features.py','contract.py','native_arena.py','duel_r137_response_search.py']
def response_sources():return {n:H(Path(__file__).with_name(n).read_bytes()) for n in RESPONSE_FILES}
def strict(raw,o):
 if not isinstance(raw,dict) or set(raw)-{'move','turn','fire','tankType'}:raise ValueError('R137 raw response keys')
 norm=action(raw)
 if o['phase']=='preparation':
  if raw!={}:raise ValueError('R137 fixed public opponent keep during prep')
 elif o['phase']=='battle':
  if 'tankType' in raw or set(raw)!={'move','turn','fire'}:raise ValueError('R137 exact continuous battle command')
 else:raise ValueError('phase')
 return norm
class Response:
 def __init__(self):self.map_sha=None;self.graph=None;self.cache={};self.source_sha=H(canon(response_sources()).encode())
 def __call__(self,o,c):
  k=pubsha(o,c);m=H(canon(o['map']).encode())
  if self.map_sha is None:self.graph=Graph(o['map']);self.map_sha=m
  if m!=self.map_sha:raise ValueError('R137 public map changed')
  if k not in self.cache:
   raw,detail=choose(o,c,self.graph);norm=strict(raw,o);rec=dict(public_sha=k,response_source=self.source_sha,response_id=RESPONSE_ID,raw=raw,normalized=norm,reason=detail.get('reason'),used_raw=bool(detail.get('used_raw',False)))
   self.cache[k]=rec
  return self.cache[k]
class Search(RootPriorSimultaneousSearch):
 def __init__(self,*args,hero,response,**kw):
  super().__init__(*args,**kw)
  if hero not in (0,1) or not isinstance(response,Response):raise ValueError('R137 explicit response')
  self.hero=hero;self.response=response;self.context+=b'\0R137:'+response.source_sha.encode()+bytes([hero]);self.offer_log={};self.edge_log=[]
 def _descend(self,node,remaining):
  if node.arena.terminal or node.depth>=self.depth:node.visits+=1;return node.direct
  h=self.hero;opp=1-h;idx=self._select(node,h,remaining);assert encode(node.arena,h)[2][idx]
  ob,co=node.arena.observation(opp);offer=self.response(ob,co);key=(native(node.arena),node.depth);rec=dict(node_sha=key[0],depth=key[1],tick=node.arena.tick,**offer)
  if key in self.offer_log:assert self.offer_log[key]==rec
  else:self.offer_log[key]=rec
  pair=[-1,-1];pair[h]=idx;pair=tuple(pair)
  if node is self.root:self.root_joint_visits[pair]=self.root_joint_visits.get(pair,0)+1
  if pair in node.children:leaf=self._descend(node.children[pair],remaining)
  else:
   a=node.arena.clone();acts=[None,None];acts[h]=dict(ACTIONS[idx]);acts[opp]=dict(offer['raw']);a.advance(acts);assert a.tick>node.arena.tick
   child,new=self._init(a,node.depth+1);node.children[pair]=child;self.edge_log.append(dict(parent_sha=key[0],parent_depth=key[1],hero_action=idx,response_public_sha=offer['public_sha'],response_raw=offer['raw'],child_sha=native(a),child_depth=node.depth+1));leaf=child.direct if new else self._descend(child,remaining)
  self._backup(node,pair,leaf);return leaf
 def run(self,arena,playouts):
  if self.root is not None or arena.n!=2 or arena.terminal or not 1<=playouts<=10000:raise ValueError('R137 live 2P root')
  if isinstance(self.evaluator,NetworkEvaluator):self.evaluator.verify()
  self.root,_=self._init(arena,0)
  for i in range(playouts):self._descend(self.root,playouts-i)
  v=np.zeros((2,ACTION_COUNT),np.int32)
  for k,arm in self.root.arms[self.hero].items():v[self.hero,k]=int(arm.snapshot(self.hero,0)['visits'])
  assert v[self.hero].sum()==playouts and not self.root.arms[1-self.hero] and sum(self.root_joint_visits.values())==playouts
  if isinstance(self.evaluator,NetworkEvaluator):self.evaluator.verify()
  return v
