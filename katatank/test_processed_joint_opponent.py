"""Pair validation must not reinterpret one-seat conditionals as a rival target."""
import unittest
from unittest.mock import patch

class PairedOpponentContract(unittest.TestCase):
    def test_only_actual_joint_pairs(self):
        try:
            import numpy as np
            from katatank.processed_joint_opponent import paired,SCHEMA
        except ImportError:
            self.skipTest("NumPy required")
        d=dict(schema=SCHEMA,source='simultaneous_marginal_search',seat=np.array([0,1,0,1]),tick=np.array([0,0,4,4]),chosen=np.array([1,2,3,4]),joint_replay=np.array([[1,2],[3,4]]))
        # Isolate the pairing boundary. Full numerical target validation is
        # covered by policy_target_schema and the actual R115 replay/fit.
        with patch('katatank.processed_joint_opponent.validate_targets') as target_check:
            self.assertEqual(paired(d).tolist(),[1,0,3,2])
            target_check.assert_called_once()
            for key,value in [('source','conditioned_exact'),('seat',np.array([1,0,0,1])),('tick',np.array([0,4,4,4])),('tick',np.array([0,0,0,0])),('joint_replay',np.array([[2,1],[3,4]]))]:
                with self.subTest(key=key,value=str(value)),self.assertRaises(ValueError):paired(dict(d,**{key:value}))
if __name__=='__main__':unittest.main()
