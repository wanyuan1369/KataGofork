import unittest
from katatank.duel_round import follow
class NextRound(unittest.TestCase):
 def test_no_shot_not_so_good(self):
    s=dict(games=16,valid=16,own_shots=0,self_hits=0,selfshot_deaths=0,hits_on_opponent=0,WDL={'loss':16})
    ids={z['id'] for z in follow(s,False)};self.assertTrue({'never_fired','real_offense','not_blind'}<=ids)
 def test_no_promotion_from_one_narrow_win(self):
    s=dict(games=2,valid=1,own_shots=1,self_hits=1,hits_on_opponent=1,WDL={'win':1})
    self.assertTrue({'invalid','safety','replicate'}<={z['id'] for z in follow(s,False)})
