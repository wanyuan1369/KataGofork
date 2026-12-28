import copy,concurrent.futures,unittest
from unittest.mock import patch
from katatank.duel_decision_cache import DecisionFireCache
class CacheTest(unittest.TestCase):
    def setUp(self):
        self.o={'tick':100,'self':{'id':'p0'},'map':{'walls':[]},'bullets':[]}
        self.c={'playerId':'p0','physicsHz':60}
    def test_single_observation_matches_once(self):
        with patch.object(DecisionFireCache,'short_compute',side_effect=[frozenset({8,12}),frozenset({7})]) as a,patch('katatank.duel_flight_oracle.full_flight',side_effect=[(True,4),(False,0)]) as b:
            with DecisionFireCache(self.o,self.c) as d:
                self.assertEqual(d.short_ids(self.o,self.c),{8,12});self.assertEqual(d.short_ids(self.o,self.c),{8,12})
                self.assertEqual(d.long(self.o,self.c),(True,4));self.assertEqual(d.long(self.o,self.c),(True,4))
                self.assertEqual((a.call_count,b.call_count,d.short_hits,d.long_hits),(1,1,1,1))
            self.assertEqual(d.short_ids(self.o,self.c),{7});self.assertEqual(d.long(self.o,self.c),(False,0))
            self.assertEqual((a.call_count,b.call_count),(2,2))
            with self.assertRaises(RuntimeError):d.__enter__()
    def test_tick_map_seat_mutation_never_reuses(self):
        for mutate in (lambda o,c:o.update(tick=104), lambda o,c:o['map']['walls'].append({'x':1}),lambda o,c:c.update(playerId='p1'),lambda o,c:o['self'].update(id='p1')):
            o=copy.deepcopy(self.o);c=copy.deepcopy(self.c)
            with self.subTest(mutation=mutate),patch.object(DecisionFireCache,'short_compute',side_effect=[frozenset({8}),frozenset({12}),frozenset()]) as a,DecisionFireCache(o,c) as d:
                self.assertEqual(d.short_ids(o,c),{8});mutate(o,c)
                self.assertEqual(d.short_ids(o,c),{12});self.assertEqual(d.short_ids(self.o,self.c),set())
                self.assertEqual(a.call_count,3);self.assertEqual(d.short_hits,0)
    def test_equal_replacement_and_exception(self):
        with patch('katatank.duel_flight_oracle.full_flight',side_effect=[(True,4),(False,0),(False,1)]) as b:
            d=DecisionFireCache(self.o,self.c)
            with self.assertRaisesRegex(ValueError,'sentinel'):
                with d:
                    self.assertEqual(d.long(self.o,self.c),(True,4))
                    self.assertEqual(d.long(copy.deepcopy(self.o),self.c),(False,0))
                    raise ValueError('sentinel')
            self.assertEqual(d.long(self.o,self.c),(False,1));self.assertEqual(b.call_count,3)
    def test_separate_parallel_scopes(self):
        def f(i):
            o={'tick':i,'self':{'id':str(i)}};c={'playerId':str(i)}
            with DecisionFireCache(o,c) as d:
                return d.short_ids(o,c),d.short_ids(o,c),d.short_hits
        with patch.object(DecisionFireCache,'short_compute',side_effect=lambda o,c:frozenset({o['tick']})) as m,concurrent.futures.ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(f,range(4))),[(frozenset({i}),frozenset({i}),1) for i in range(4)])
            self.assertEqual(m.call_count,4)
    def test_mode_and_unsupported_input_fail_closed_to_original(self):
        with patch('katatank.duel_decision_cache.profile',side_effect=['locked-flight-2p-v3','locked-flight-2p-v3','unrestricted']),patch.object(DecisionFireCache,'short_compute',side_effect=[frozenset({8}),frozenset()]) as m:
            with DecisionFireCache(self.o,self.c) as d:
                self.assertEqual(d.short_ids(self.o,self.c),{8});self.assertEqual(d.short_ids(self.o,self.c),set())
                self.assertEqual(m.call_count,2)
        with patch.object(DecisionFireCache,'short_compute',return_value=frozenset()) as m:
            self.o['bad']=object()
            with DecisionFireCache(self.o,self.c) as d:
                d.short_ids(self.o,self.c);d.short_ids(self.o,self.c);self.assertEqual(m.call_count,2)

    def test_bundle_snapshot_and_numeric_type_change(self):
        with patch.object(DecisionFireCache,'short_compute',side_effect=[frozenset({8}),frozenset({12})]) as a,patch('katatank.duel_flight_oracle.full_flight',side_effect=[(True,4),(False,0)]) as b:
            with DecisionFireCache(self.o,self.c) as d:
                self.assertEqual(d.bundle(self.o,self.c,True),({8},(True,4)))
                self.assertEqual(d.bundle(self.o,self.c,True),({8},(True,4)))
                self.o['tick']=100.0 # same Python equality, different exact input type
                self.assertEqual(d.bundle(self.o,self.c,True),({12},(False,0)))
                self.assertEqual((a.call_count,b.call_count,d.short_hits,d.long_hits),(2,2,1,1))
