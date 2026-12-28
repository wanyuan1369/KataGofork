import json,struct,tempfile,unittest,zipfile
from pathlib import Path
from katatank.duel_course_targets import check
def buf(fmt,shape,values):
 char={'<i4':'i','<i2':'h','<i8':'q','|b1':'?','<f4':'f'}[fmt]
 header=repr(dict(descr=fmt,fortran_order=False,shape=shape)).encode('ascii')+b'\n'
 return b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header+struct.pack('<'+str(len(values))+char,*values)
class RealVisits(unittest.TestCase):
 def make(self,wrong=None):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);p=Path(self.tmp.name)/'a.npz'
  v=[0]*37;v[0]=2;v[8]=6;l=[False]*37;l[0]=l[8]=True
  if wrong=='marginal':v[0],v[8]=6,2
  if wrong=='mask':l[8]=False
  arrays={'search_visits':('<i4',(1,37),v),'legal':('|b1',(1,37),l),'root_joint_offsets':('<i8',(2,),[0,2]),'root_joint_actions':('<i2',(2,2),[0,1,8,3]),'root_joint_counts':('<i4',(2,),[2,6]),'row_terminal_points':('<f4',(1,),[0]),'sequence_prefix':('<i4',(1,),[0])}
  with zipfile.ZipFile(p,'w') as z:
   for n,args in arrays.items():z.writestr(n+'.npy',buf(*args))
  return p
 def test_exact(self):self.assertEqual(check(self.make(),0,0,1,8,1)['actual_fire_visit_weight'],6)
 def test_wrong_marginal(self):
  with self.assertRaisesRegex(ValueError,'marginal'):check(self.make('marginal'),0,0,1,8,1)
 def test_illegal(self):
  with self.assertRaisesRegex(ValueError,'marginal'):check(self.make('mask'),0,0,1,8,1)
 def test_wrong_seat(self):
  with self.assertRaisesRegex(ValueError,'marginal'):check(self.make(),1,0,1,8,1)
 def test_wrong_terminal(self):
  with self.assertRaisesRegex(ValueError,'terminal'):check(self.make(),0,100,1,8,1)
