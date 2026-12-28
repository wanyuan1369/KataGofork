"""Privileged offline deterministic public-response conditional MCTS.
Keep original own marginal selection/FPU/PUCT/recompute, neural leaf value,
root noise/LCB and own V3 action set. At each simulated node replace ONLY
opponent joint action selection by same own-rival public continuous response.
Opponent command is referee-legal independently of our protective mask.
No opponent marginal policy/visit target is manufactured for conditional arm.
"""
import hashlib,json
import numpy as np
from katatank.root_prior_search import RootPriorSimultaneousSearch
from katatank.simultaneous_search import NetworkEvaluator
from katatank.nn_features import ACTIONS,ACTION_COUNT,encode
from katatank.duel_frontload_course import native,rival
from katatank.native_arena import action

def nearest(raw):
    vals=[(abs(float(a.get('move',0))-float(raw.get('move',0)))+abs(float(a.get('turn',0))-float(raw.get('turn',0))),i) for i,a in enumerate(ACTIONS) if i>=7 and bool(a.get('fire'))==bool(raw.get('fire'))]
    return min(vals)
def pubsha(a,seat):
    return hashlib.sha256(json.dumps(a.observation(seat),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
class ConditionedRivalSearch(RootPriorSimultaneousSearch):
    def __init__(self,*args,hero,**kw):
        super().__init__(*args,**kw)
        if hero not in (0,1):raise ValueError('2P hero seat')
        self.hero=hero;self.context+=b'\0conditioned-own-rival:'+bytes([hero]);self.offer_log={};self.edge_log=[]
    def _descend(self,node,remaining):
        if node.arena.terminal or node.depth>=self.depth:
            node.visits+=1;return node.direct
        h=self.hero;o=1-h
        k=self._select(node,h,remaining)
        assert encode(node.arena,h)[2][k]
        # Exact continuous public rival command, not discretized or filtered by
        # own V3. The discrete nearest action is diagnostic ONLY.
        raw=rival(*node.arena.observation(o));cmd=action(raw)
        if node.arena.tick<60:raise ValueError('conditional course uses battle roots only')
        err,near=nearest(cmd);key=native(node.arena)
        desc=dict(node_sha=key,depth=node.depth,tick=node.arena.tick,op_public_sha=pubsha(node.arena,o),actual_continuous_offer=cmd,nearest_discrete_action=near,quantization_L1=err,nearest_v3_legal=bool(encode(node.arena,o)[2][near]))
        if (key,node.depth) in self.offer_log:assert self.offer_log[(key,node.depth)]==desc
        else:self.offer_log[(key,node.depth)]=desc
        # -1 marks CONDITIONAL, not a dead opponent and not an opponent visit.
        pair=[-1,-1];pair[h]=k;pair=tuple(pair)
        if node is self.root:self.root_joint_visits[pair]=self.root_joint_visits.get(pair,0)+1
        if pair in node.children:leaf=self._descend(node.children[pair],remaining)
        else:
            a=node.arena.clone();joint=[None,None];joint[h]=dict(ACTIONS[k]);joint[o]=cmd;a.advance(joint)
            assert a.tick>node.arena.tick
            child,new=self._init(a,node.depth+1);node.children[pair]=child
            self.edge_log.append(dict(parent_sha=key,parent_depth=node.depth,hero_action=k,opponent_command=cmd,child_sha=native(a),child_depth=child.depth))
            leaf=child.direct if new else self._descend(child,remaining)
        # Existing original backing function skips -1; only own searched
        # marginal gets a sample. Opponent leaf value still evaluated by NN.
        self._backup(node,pair,leaf);return leaf
    def run(self,arena,playouts):
        if self.root is not None or arena.n!=2 or arena.terminal or arena.tick<60 or not 1<=playouts<=10000:raise ValueError('live battle root')
        if isinstance(self.evaluator,NetworkEvaluator):self.evaluator.verify()
        self.root,_=self._init(arena,0)
        for i in range(playouts):self._descend(self.root,playouts-i)
        v=np.zeros((2,ACTION_COUNT),np.int32)
        for k,arm in self.root.arms[self.hero].items():v[self.hero,k]=int(arm.snapshot(self.hero,0)['visits'])
        assert v[self.hero].sum()==playouts and not self.root.arms[1-self.hero] and sum(self.root_joint_visits.values())==playouts
        if isinstance(self.evaluator,NetworkEvaluator):self.evaluator.verify()
        return v
