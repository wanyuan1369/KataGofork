"""Restricted single-file export for one original V15 b2c16 primary policy head.
The software result is a research/deployment capability, not a strong model.
The original model is the oracle: the frozen exported program has no torch
runtime and sees ONLY the original public observation, instant-contact profile.
"""
import argparse,ast,base64,hashlib,io,json,operator,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sh(b):return hashlib.sha256(b).hexdigest()
def sources(path,definitions):
 t=(ROOT/path).read_text();tree=ast.parse(t)
 seen={}
 for node in tree.body:
  if isinstance(node,(ast.FunctionDef,ast.ClassDef)):seen[node.name]=ast.get_source_segment(t,node)
  if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):seen[node.targets[0].id]=ast.get_source_segment(t,node)
 return '\n'.join(seen[n] for n in definitions)
def public_encoder():
 # Bundle the original implementations rather than reconstruct the game. Pin
 # one certificate profile; do not bundle or call any native solver.
 s=sources('katatank/nn_features.py',['FEATURE_SCHEMA','POS_LEN','SPATIAL','TANK_FIELDS','GLOBAL','ACTIONS','ACTION_COUNT','encode_public'])
 s=s.replace('        from katatank.duel_safe_fire import profile,contact,allowed\n','        contact=_cert_contact\n')
 # Keep the dead branches fail-closed instead of shipping a dormant import.
 s=s.replace('            from katatank.duel_forward_cert import certifier','            raise RuntimeError("wide profile not exported")')
 s=s.replace('            from katatank.duel_flight_oracle import full_flight','            raise RuntimeError("wide profile not exported")')
 return sources('katatank/contract.py',['TANK_TYPES','PLAYER_COUNTS','BATTLE_ACTIONS','legal_actions'])+'\n'+sources('katatank/duel_safe_fire.py',['point_segment','contact','_contact','allowed'])+'\n_cert_contact=contact\ndef profile():return "instant-contact-2p-v1"\n'+s
HEADER="""# Research-only frozen 2P V15 network, not a winning or approved submission.
# Runtime: numpy and Python standard library only. No env switches or opponent code.
import numpy as np
from itertools import product
import math,base64,io,hashlib
def _conv(x,w,bias=None,stride=(1,1),padding='same'):
 if tuple(stride)!=(1,1) or padding!='same' or bias is not None:raise ValueError('unsupported frozen convolution')
 n,c,h,k=x.shape;co,ci,a,b=w.shape
 if c!=ci or a%2!=1 or b%2!=1:raise ValueError('shape')
 if a==1 and b==1:return (w[:,:,0,0]@x.reshape(n,c,-1)).reshape(n,co,h,k)
 q=np.pad(x,((0,0),(0,0),(a//2,a//2),(b//2,b//2)))
 y=np.lib.stride_tricks.sliding_window_view(q,(a,b),axis=(2,3)).transpose(0,2,3,1,4,5).reshape(n,h*k,c*a*b)
 return (y@w.reshape(co,-1).T).transpose(0,2,1).reshape(n,co,h,k)
def _slice(x,dim=0,start=None,end=None,step=1):
 a=[slice(None)]*x.ndim;a[dim]=slice(start,end,step);return x[tuple(a)]
def _linear(x,w,b=None):
 z=x@w.T
 return z if b is None else z+b
def _sum(x,dims=None,keep=False):return np.sum(x,axis=None if dims is None else tuple(dims),keepdims=keep)
"""
def export(checkpoint,out,*,encoder_source=None,header=None,expected_no_lr_warmup=None):
 import torch,numpy as np
 from katatank.checkpoint import load_checkpoint
 torch.set_num_threads(1)
 trained=load_checkpoint(checkpoint,expected_config='b2c16',expected_no_lr_warmup=expected_no_lr_warmup);m=trained.model.eval()
 class Head(torch.nn.Module):
  def __init__(self,m):super().__init__();self.m=m
  def forward(self,s,g):return self.m(s,g)[0][0][:,:37,:]
 graph=torch.export.export(Head(m),(torch.ones(1,40,19,19),torch.ones(1,143)),strict=False)
 root=graph.graph_module;spec={x.arg.name:x for x in graph.graph_signature.input_specs}
 lines=[];weights={};cache={}
 def rec(obj,gm,outer=None,select=None):
  if isinstance(obj,torch.fx.Node):
   key=(id(gm),id(obj),select);name='v'+str(len(lines))
   if key in cache:return cache[key]
   def expr(n,sel=None):return rec(n,gm,outer,sel)
   if obj.op=='placeholder':
    if outer: return outer[obj.name]()
    sp=spec[obj.name]
    if sp.target is None:return obj.name
    ident='w'+str(len(weights));weights[ident]=graph.state_dict[sp.target].detach().cpu().numpy();val='W['+repr(ident)+']';cache[key]=val;return val
   if obj.op!='call_function':raise ValueError((obj.op,obj.target))
   t=str(obj.target)
   if t=='<built-in function getitem>':
    a,i=obj.args
    if str(a.target)=='wrap_with_autocast':return expr(a,i)
    if str(a.target)=='aten.max.dim' and i==0:return expr(a,0)
    raise ValueError(('getitem',a,i))
   if t=='wrap_with_autocast':
    dev,dtype,enabled,cache_on,sub,*vals=obj.args
    if enabled or cache_on:raise ValueError('unsupported enabled precision context')
    sg=getattr(gm,sub.target);pl=[n.name for n in sg.graph.nodes if n.op=='placeholder'];outn=next(n for n in sg.graph.nodes if n.op=='output');assert len(pl)==len(vals)
    return rec(outn.args[0][select],sg,dict(zip(pl,[(lambda x=x:expr(x)) for x in vals])))
   a=[expr(x) for x in obj.args if not isinstance(x,torch.dtype)];name='v'+str(len(lines))
   simple={'aten.conv2d.padding':'_conv','aten.linear.default':'_linear','aten.unsqueeze.default':'np.expand_dims','aten.squeeze.dim':'np.squeeze','aten.sqrt.default':'np.sqrt','aten.cat.default':'np.concatenate','aten.sum.dim_IntList':'_sum','aten.sum.default':'_sum','aten.slice.Tensor':'_slice','aten.view.default':'np.reshape'}
   pair={'aten.add.Tensor':'+','aten.sub.Tensor':'-','aten.mul.Tensor':'*','aten.div.Tensor':'/'}
   if t in simple:val=simple[t]+'('+','.join(a)+')'
   elif t=='aten.rsub.Scalar':val='('+a[1]+'-'+a[0]+')'
   elif t in pair:val='('+a[0]+pair[t]+a[1]+')'
   elif t in ('aten.relu.default','aten.relu_.default'):val='np.maximum('+a[0]+',0)'
   elif t=='aten._to_copy.default':
    if len(obj.args)!=1 or obj.kwargs!={'dtype':torch.float32}:raise ValueError('unsupported _to_copy' )
    val=a[0]+'.astype(np.float32,copy=True)'
   elif t=='aten.to.dtype':
    if obj.args[1]!=torch.float32:raise ValueError('cast')
    val=a[0]+'.astype(np.float32,copy=False)'
   elif t=='aten.max.dim' and select==0:val='np.max('+a[0]+',axis='+a[1]+')'
   else:raise ValueError(('unsupported policy operator',t,obj.args,obj.kwargs))
   if obj.kwargs and not (t in ('aten.sum.dim_IntList','aten.sum.default','aten._to_copy.default') and obj.kwargs=={'dtype':torch.float32}):raise ValueError(('kwargs',t,obj.kwargs))
   lines.append(' '+name+'='+val);cache[key]=name;return name
  if isinstance(obj,(list,tuple)):return '['+','.join(rec(x,gm,outer) for x in obj)+']'
  if isinstance(obj,(str,bool,float,int)) or obj is None:return repr(obj)
  raise ValueError(type(obj))
 n=next(n for n in root.graph.nodes if n.op=='output');res=rec(n.args[0][0],root);buf=io.BytesIO();np.savez_compressed(buf,**weights);wb=buf.getvalue()
 code=(HEADER if header is None else header)+(public_encoder() if encoder_source is None else encoder_source)+'\n_B=base64.b85decode('+repr(base64.b85encode(wb))+')\nif hashlib.sha256(_B).hexdigest()!='+repr(sh(wb))+':raise ValueError("weights")\nwith np.load(io.BytesIO(_B),allow_pickle=False) as _z:W={k:_z[k] for k in _z.files}\ndef _forward(s,g):\n'+'\n'.join(lines)+'\n return '+res+'\n'
 code+='''def policy(o,c):
 if len(o['players'])!=2:raise ValueError('only 2P')
 s,g,l,cell,prep=encode_public(o,c)
 if not l.any():return None
 h=_forward(s[None],g[None])[0,:,361 if prep else cell]
 vals=np.where(l,h,-np.inf);p=np.exp(vals-np.max(vals));return p/p.sum()
def agent(observation,configuration):
 p=policy(observation,configuration)
 return {} if p is None else dict(ACTIONS[int(np.argmax(p))])
'''
 if 'from katatank' in code:raise ValueError('unresolved project imports')
 compile(code,'frozen-agent','exec')
 Path(out).write_text(code)
 return dict(schema='numpy-primary-v15-instant-2p-probe',checkpoint=sh(Path(checkpoint).read_bytes()),weights_sha256=sh(wb),source_sha256=sh(code.encode()),size=len(code.encode()),emitted_graph_ops=len(lines),retained_policy_parameters=len(weights),profile='instant-contact-2p-v1',limitations='CPU numpy only, no native cert, no torch value/training path or website equivalence/strength claim')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(export(a.checkpoint,a.out),indent=2))
