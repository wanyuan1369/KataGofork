import unittest
from katatank.duel_public_copy import copy_observation,fast_public_observation
class CopyScope(unittest.TestCase):
 def test_primitive_shared_reference_independent(self):
  a=[{'x':16.}];q=({'walls':a,'rules':{'radius':16,'ratio':.2}}, {'same':a})
  old=copy_observation(q)
  with fast_public_observation(True):
   v=copy_observation(q);self.assertEqual(v,old)
   self.assertIs(v[0]['walls'],v[1]['same'])
   self.assertIsNot(v[0]['walls'],q[0]['walls'])
   v[0]['walls'][0]['x']=9;self.assertEqual(v[1]['same'][0]['x'],9);self.assertEqual(q[0]['walls'][0]['x'],16.)
   with self.assertRaises(RuntimeError):
    with fast_public_observation(True):pass
  self.assertEqual(copy_observation(q),old)
 def test_unsupported_value_falls_back(self):
  class Item:
   def __init__(self):self.value=[1]
  q={'obj':Item()}
  with fast_public_observation(True):v=copy_observation(q)
  self.assertIsNot(v['obj'],q['obj']);self.assertEqual(v['obj'].value,q['obj'].value)
  with self.assertRaises(ValueError):
   with fast_public_observation(1):pass
