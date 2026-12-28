import unittest
from katatank.registered_course import binding,exact_source
from katatank.duel_wall_motion_features import pose4,project
class OriginalSoftProfile(unittest.TestCase):
 def test_distinct_model_recipe(self):
  schema='katatank-r97-r92-processed-player-soft-pvt-v1';a,s=binding(schema);old,t=binding('katatank-r92-two-source-conditional-course16-pvt-v1')
  self.assertNotEqual(a.REGISTRY_SHA,old.REGISTRY_SHA)
  self.assertEqual(a.RECIPE['base_registry'],old.REGISTRY_SHA)
  self.assertEqual(a.RECIPE['coefficient'],8.)
  self.assertFalse(exact_source(dict(schema=schema,source=t),schema))
class ExactWallMovement(unittest.TestCase):
 def test_real_alias_geometry(self):
  def obs(x):return dict(phase='battle',self=dict(x=350.,y=570.,angle=0.,moveSpeed=165.,turnSpeed=4.125),map=dict(walls=[dict(x1=x,y1=260.,x2=x,y2=880.)]))
  self.assertEqual(pose4(obs(366.02),1.,0.),(350.02,570.,0.))
  self.assertEqual(pose4(obs(377.),1.,0.),(361.,570.,0.))
  self.assertEqual(pose4(obs(366.02),0.,0.),(350.,570.,0.))
  with self.assertRaises(ValueError):pose4(obs(377.),2.,0.)
 def test_projection_nearest_segment(self):
  self.assertEqual(project(1.,0.,[(0.,-50.,0.,50.)]),(16.,0.))
  self.assertEqual(project(20.,0.,[(0.,-50.,0.,50.)]),(20.,0.))
