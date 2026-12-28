import unittest
from katatank.registered_mechanics import group_spec
class Param:pass
class Model:
 def __init__(self):self.a=Param();self.b=Param()
 def named_parameters(self):return [('a',self.a),('b',self.b)]
class Optimizer:
 def __init__(self,m):self.param_groups=[dict(params=[m.a,m.b],momentum=.9,weight_decay=.01,lr=1e-5)]
class Trainer:
 def __init__(self):self.model=Model();self.optimizer=Optimizer(self.model)
class NamedGroups(unittest.TestCase):
 def test_exact_group_hyperparameter_identity(self):
  t=Trainer();h=group_spec(t);t.optimizer.param_groups[0]['momentum']=.91
  self.assertNotEqual(h,group_spec(t))
 def test_order_changed(self):
  t=Trainer();h=group_spec(t);t.optimizer.param_groups[0]['params'].reverse()
  self.assertNotEqual(h,group_spec(t))
 def test_foreign_parameter(self):
  t=Trainer();t.optimizer.param_groups[0]['params'][0]=Param()
  with self.assertRaises(ValueError):group_spec(t)
 def test_duplicate_parameter(self):
  t=Trainer();t.optimizer.param_groups[0]['params'][0]=t.model.b
  with self.assertRaises(ValueError):group_spec(t)
