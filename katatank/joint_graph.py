"""Game-facing transition boundary for graph search, not an MCTS policy.
Every successor is generated from one complete simultaneous joint action.
No player observes another player's pending move.
"""
import json
import math
import struct
from katatank.native_arena import action
from katatank.edge_bridge import catch_up

def joint_key(actions,n):
    if len(actions)!=n:raise ValueError("one action per seat required")
    normalized=[action(a) for a in actions]
    # Canonical encoding of externally supplied finite actions, not a
    # discrete action restriction. Use IEEE float bytes to avoid rounding.
    out=bytearray()
    for a in normalized:
        t=a.get("tankType","")
        out.extend(struct.pack(">dd?B",a["move"],a["turn"],a["fire"],len(t)))
        out.extend(t.encode("ascii"))
    return bytes(out),normalized

class JointGraph:
    """Bind a supplied state table and edge component to the native referee.

    Explicit context must cover NN model, evaluator history, and any other
    search-relevant external state. Node lifetime and graph backup pending.
    """
    def __init__(self,table,edge_dll):
        self.table=table;self.edge_dll=edge_dll
        self.edges={}
    def transition(self,arena,context,actions,successor_context):
        if arena.terminal:raise ValueError("terminal")
        key,normalized=joint_key(actions,arena.n)
        parent=self.table.intern(arena,context)
        child=arena.clone()
        child.advance(normalized)
        target=self.table.intern(child,successor_context)
        e=(parent,key,target)
        self.edges.setdefault(e,0)
        return child,e
    def catch_up_edge(self,edge,child_visits,leak_probability,leak_draw):
        if edge not in self.edges:raise ValueError("unregistered edge")
        caught,new_count=catch_up(self.edge_dll,child_visits,self.edges[edge],leak_probability,leak_draw)
        self.edges[edge]=new_count
        return caught
