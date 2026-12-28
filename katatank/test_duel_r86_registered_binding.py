import unittest
from katatank.registered_course import binding,exact_source,source_metadata
from katatank.course80_row_commitment import REGISTRY_SHA
class ExplicitRecipe(unittest.TestCase):
 def test_only_known_schema(self):
  m,source=binding('katatank-r80-conditional-course16-pvt-v1')
  self.assertEqual(m.REGISTRY_SHA,REGISTRY_SHA)
  self.assertEqual(source,'conditional_responsive_marginal_search_course16')
  with self.assertRaises(ValueError):binding('arbitrary-course-claimed-by-caller')
 def test_relabel_does_not_equal_registered_source(self):
  self.assertFalse(exact_source(dict(schema='katatank-r80-conditional-course16-pvt-v1',source='simultaneous_marginal_search'),'katatank-r80-conditional-course16-pvt-v1'))
  self.assertTrue(source_metadata(dict(course_row_ids=[0],schema='unrelated')))
 def test_old_metadata_without_rows_detected(self):
  self.assertTrue(source_metadata(dict(course_label_sha='a'*64)))
  self.assertFalse(source_metadata(dict(schema='legacy-unrelated-source')))
