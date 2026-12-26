"""Executable bounded integration path, NOT the complete KataGo search.
A caller supplies joint candidates and priors from one pre-action state,
plus direct evaluation for one explicit seat. A joint choice is NOT a
deployable tank move or a model of adversarial simultaneous play.
"""
from dataclasses import dataclass,field
import math
from katatank import child_selection as selection,fpu_bridge as fpu
from katatank.recompute_bridge import recompute,Child,Direct,Params
from katatank.joint_graph import JointGraph,joint_key

STAT_NAMES=("winLossValueAvg","noResultValueAvg","scoreMeanAvg","scoreMeanSqAvg","leadAvg","utilityAvg","utilitySqAvg","weightSum","weightSqSum")

@dataclass
class Node:
    arena:object
    depth:int
    direct:Direct
    initial:dict
    stats:dict
    candidates:list
    edges:dict=field(default_factory=dict)

class SearchPath:
    """Single-thread integration harness, explicit fixed-seat perspective.
    No live bias/cache/cap state, root noise RNG, or final move selection.
    These modes are refused, not silently disabled. Keep this harness out of
    official submissions until full simultaneous-player policy is integrated.
    """
    def __init__(self,table,edge_dll,puct_dll,fpu_dll,selection_dll,recompute_dll,
                 evaluator,candidates,score,derivative,seat,context,depth,
                 recompute_params,fpu_params,selection_params,cpuct,leak=0,leak_draw=None):
        if not isinstance(context,bytes) or not context or not 1<=depth<=32:raise ValueError("context/depth")
        if recompute_params.enableBias or recompute_params.useEvalCache or recompute_params.visitCap or recompute_params.patternBonus or selection_params.wideRootNoise:
            raise ValueError("live bias/cache/cap/pattern/noise state not integrated")
        if not 0<=leak<=1 or (leak>0 and leak_draw is None):raise ValueError("explicit leak draw required")
        if len(cpuct)!=3 or not all(math.isfinite(x) for x in cpuct) or min(cpuct[:2])<0 or cpuct[2]<=0:raise ValueError("cpuct")
        self.graph=JointGraph(table,edge_dll);self.puct=puct_dll;self.fpu=fpu_dll
        self.sel=selection_dll;self.recompute=recompute_dll;self.eval=evaluator;self.propose=candidates
        self.score=score;self.derivative=derivative;self.seat=seat;self.context=context;self.depth=depth
        self.rp=recompute_params;self.fp=fpu_params;self.sp=selection_params;self.cpuct=cpuct
        self.leak=leak;self.draw=leak_draw;self.nodes={};self.root=None;self.catchups=0;self.max_depth=0
    def ctx(self,depth):
        return b"KataTank-path-v1\0"+len(self.context).to_bytes(4,"big")+self.context+self.seat.to_bytes(1,"big")+depth.to_bytes(2,"big")
    def _params(self,depth):
        p=Params.from_buffer_copy(self.rp);p.white=1;p.isRoot=int(depth==0)
        return p
    def _init(self,arena,depth):
        ident=self.graph.table.intern(arena,self.ctx(depth))
        if ident in self.nodes:return ident
        # All callbacks receive separate clones, not the parent search object.
        direct=self.eval(arena.clone(),self.seat)
        if not isinstance(direct,Direct):raise ValueError("explicit Direct output required")
        direct=Direct.from_buffer_copy(direct)
        stats,_=recompute(self.recompute,self._params(depth),[],direct,None,self.score,self.derivative)
        candidates=[]
        if not arena.terminal and depth<self.depth:
            seen=set()
            for actions,prior in self.propose(arena.clone(),self.seat):
                key,normalized=joint_key(actions,arena.n)
                if key in seen or not math.isfinite(prior) or not 0<prior<=1:raise ValueError("duplicate/invalid joint prior")
                seen.add(key);candidates.append((key,normalized,float(prior)))
            if not candidates or len(candidates)>362 or abs(sum(c[2] for c in candidates)-1)>1e-5:
                raise ValueError("joint priors must sum to one; finite component capacity")
        self.nodes[ident]=Node(arena.clone(),depth,direct,dict(stats),dict(stats),candidates)
        self.max_depth=max(self.max_depth,depth)
        return ident
    def _backup(self,node):
        cs=[]
        for index,e in node.edges.items():
            c=self.nodes[e[2]].stats
            cs.append(Child(int(c["visits"]),self.graph.edges[e],*[c[k] for k in STAT_NAMES],node.candidates[index][2]))
        # Exact original recompute uses child snapshots and direct NN values.
        # The isolated ABI starts at zero visits. No visit-cap mode is allowed;
        # accumulate the visit counter separately across calls, retaining
        # the original recomputed moments rather than averaging old means.
        new,_=recompute(self.recompute,self._params(node.depth),cs,node.direct,None,self.score,self.derivative)
        new["visits"]+=node.stats["visits"]
        node.stats=new
    def _descend(self,ident,remaining):
        node=self.nodes[ident]
        if not node.candidates:
            # Repeated identical, deterministic direct leaf evaluation.
            # Same constant-weight samples as upstream addLeafValue;
            # moments are unchanged and weights accumulate, not re-averaged.
            node.stats["visits"]+=1
            node.stats["weightSum"]+=node.initial["weightSum"]
            node.stats["weightSqSum"]+=node.initial["weightSqSum"]
            return
        weights={}
        for idx,e in node.edges.items():
            c=self.nodes[e[2]].stats
            weights[idx]=c["weightSum"]*(self.graph.edges[e]/max(c["visits"],1))
        mass=sum(node.candidates[idx][2] for idx in node.edges)
        s=node.stats
        fv,_,wpv,stdev=fpu.evaluate(self.fpu,self.fp,int(s["visits"]),s["weightSum"],s["utilityAvg"],s["utilitySqAvg"],node.initial["utilityAvg"],1,node.depth==0,min(mass,1))
        total=sum(weights.values());maximum=max(weights.values(),default=0.)
        scale=self.puct.kt_scale(total,stdev,*self.cpuct)
        best=None;best_score=-math.inf
        for i,(_,_,prior) in enumerate(node.candidates):
            common=dict(scale=scale,totalWeight=total,fpu=fv,parentWeightPerVisit=wpv,maxChildWeight=maximum,
                upperBoundVisitsLeft=remaining,policy=prior,white=1,root=int(node.depth==0),countEdgeVisit=1,duringSearch=1)
            if i in node.edges:
                e=node.edges[i]
                a=selection.from_snapshot(self.nodes[e[2]].stats,self.graph.edges[e],existing=1,**common)
            else:a=selection.Input(existing=0,**common)
            v=selection.evaluate(self.sel,self.sp,a)
            if v>best_score:best_score=v;best=i
        if best is None or best_score<=-1e40:raise RuntimeError("no selectable joint candidate")
        if best not in node.edges:
            child,e=self.graph.transition(node.arena,self.ctx(node.depth),node.candidates[best][1],self.ctx(node.depth+1))
            if child.tick<=node.arena.tick:raise RuntimeError("nonprogressing physics")
            existed=e[2] in self.nodes
            if self._init(child,node.depth+1)!=e[2]:raise RuntimeError("graph key drift")
            node.edges[best]=e
            if not existed:
                self.graph.edges[e]+=1;self._backup(node);return
        e=node.edges[best];target=self.nodes[e[2]]
        # Catch up on an already evaluated transposition before descending.
        draw=bool(self.draw()) if self.leak>0 and self.graph.edges[e]<target.stats["visits"] else False
        if self.graph.catch_up_edge(e,int(target.stats["visits"]),self.leak,draw):
            self.catchups+=1;self._backup(node);return
        self._descend(e[2],remaining)
        self.graph.edges[e]+=1;self._backup(node)
    def run(self,arena,visits):
        if not 0<=self.seat<arena.n or not 1<=visits<=10000:raise ValueError("seat/visits")
        if self.root is not None:raise RuntimeError("single root per harness")
        self.root=self._init(arena,0)
        for i in range(1,visits):self._descend(self.root,visits-i)
        root=self.nodes[self.root]
        return {"root_visits":int(root.stats["visits"]),"nodes":len(self.nodes),"max_depth":self.max_depth,
                "catchups":self.catchups,"edge_visits":[self.graph.edges[root.edges[i]] if i in root.edges else 0 for i in range(len(root.candidates))],
                "utility":root.stats["utilityAvg"]}
