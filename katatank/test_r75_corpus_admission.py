"""Numerical local source-gate controls for explicit single-seat PVT."""
import unittest
import numpy as np
from katatank.policy_target_schema import validate_targets,CONDITIONAL_SCHEMA,CONDITIONAL_SOURCE,CONDITIONAL_CORPUS_SHA,LCB_PROFILE
class SingleSeat(unittest.TestCase):
 def test_other_hex_receipt_is_rejected_before_stats(self):
  d=dict(schema=CONDITIONAL_SCHEMA,source=CONDITIONAL_SOURCE,target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile='upstream-selfplay1-coverage-diagnostic',search_visits=np.array([[8,0]]),legal=np.array([[True,True]]),seat=np.array([0]),hero_seat=0,conditional_mode='guide',terminal_points=np.array([50.,50.]),corpus_receipt_sha='a'*64)
  with self.assertRaisesRegex(ValueError,'conditional one-seat'):validate_targets(d)
 def test_wrong_seat_even_known_receipt(self):
  d=dict(schema=CONDITIONAL_SCHEMA,source=CONDITIONAL_SOURCE,target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile='upstream-selfplay1-coverage-diagnostic',search_visits=np.array([[8,0]]),legal=np.array([[True,True]]),seat=np.array([1]),hero_seat=0,conditional_mode='guide',terminal_points=np.array([50.,50.]),corpus_receipt_sha=CONDITIONAL_CORPUS_SHA)
  with self.assertRaisesRegex(ValueError,'conditional one-seat'):validate_targets(d)
