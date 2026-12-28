"""Inspect hashed NumPy-format targets using bounded stdlib decoding; no pickle.
Checks that recorded per-player raw visits reconstruct from actual joint counts.
This deliberately does NOT equate raw marginal counts and KataGo's Go-specific
playSelectionValues target (which also applies retrospective selection).
"""
import ast,hashlib,json,math,struct,zipfile
def ck(x,msg):
 if not x:raise ValueError(msg)
def arr(z,name,kind):
 i=z.getinfo(name+'.npy');ck(i.file_size<64<<20,'array too large');b=z.read(i);ck(b[:8]==b'\x93NUMPY\x01\x00','unexpected npy header')
 n=struct.unpack('<H',b[8:10])[0];ck(n<=2048,'header excessive');d=ast.literal_eval(b[10:10+n].decode('ascii'));shape=d['shape'];size=math.prod(shape);fmt={'<i4':'i','<i2':'h','<i8':'q','|b1':'?','<f4':'f','<f8':'d'}[kind]
 ck(d['descr']==kind and d['fortran_order'] is False and all(type(v) is int and v>=0 for v in shape) and len(b)-10-n==size*struct.calcsize('<'+fmt),'unsupported array dtype/shape')
 return shape,[v[0] for v in struct.iter_unpack('<'+fmt,b[10+n:])]
def check(p,seat,score,rows,visits,prefix_rows):
 with zipfile.ZipFile(p) as z:
  shape,v=arr(z,'search_visits','<i4');ls,legal=arr(z,'legal','|b1');os,off=arr(z,'root_joint_offsets','<i8');js,a=arr(z,'root_joint_actions','<i2');ns,counts=arr(z,'root_joint_counts','<i4');ts,pts=arr(z,'row_terminal_points','<f4');ps,pre=arr(z,'sequence_prefix','<i4')
 ck(shape==ls==(rows,37) and os==(rows+1,) and js==(len(counts),2) and ns==(len(counts),) and ts==(rows,) and ps==(prefix_rows,) and all(x==score for x in pts),'incorrect dimensions/terminal target')
 ck(off[0]==0 and off[-1]==len(counts) and all(x>0 for x in counts) and len(set(pre))==len(pre) and all(0<=x<rows for x in pre),'invalid counts/prefix')
 mult=fire=windows=0
 for i in range(rows):
  ck(off[i]<off[i+1],'empty joint root');m=[0]*37;seen=set()
  for j in range(off[i],off[i+1]):
   joint=tuple(a[j*2:j*2+2]);ck(all(0<=k<37 for k in joint) and joint not in seen,'illegal/duplicate joint');seen.add(joint);m[joint[seat]]+=counts[j]
  l=legal[i*37:i*37+37];ck(v[i*37:(i+1)*37]==m and all(p or k==0 for p,k in zip(l,m)) and sum(m)==visits,'actual joint marginal does not reproduce stored legal visits')
  mult+=sum(x>0 for x in m)>1;fire+=sum(m[8::2]);windows+=any(l[8::2])
 return dict(rows=rows,total_raw_visits=sum(v),multiple_children_rows=mult,rows_with_any_legal_fire=windows,actual_fire_visit_weight=fire)
