import unittest
from katatank.duel_development_roster import require,SCOPE,fingerprint
class RefuseCustomAsStandard(unittest.TestCase):
 def test_order_independent_and_seed_sensitive(self):
  a=[('m','setup','x',0),('m','setup','x',1)];self.assertEqual(fingerprint(a),fingerprint(reversed(a)));b=list(a);b[1]=('m','different-start','x',1);self.assertNotEqual(fingerprint(a),fingerprint(b))
 def test_sixteen_synthetic_wins_still_not_expected_roster(self):
  x=[(str(i),'generated','x',seat) for i in range(8) for seat in (0,1)]
  with self.assertRaisesRegex(ValueError,'generated near-start'):require(SCOPE,x)
  self.assertFalse(require('custom-curriculum-only',x)['registered_original_starts'])
