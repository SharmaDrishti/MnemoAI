import math
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from mnemoai.adaptive import AdaptiveConfig, AdaptiveMemoryStore
from mnemoai.clock import SimulationClock

class Embedder:
    def embed(self, text):
        return {'a':[1,0], 'b':[0.99,0.1], 'c':[0,1], 'query':[1,0]}[text]

class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=os.path.join(self.tmp.name,'a.db');self.clock=SimulationClock(datetime(2025,1,1,tzinfo=timezone.utc))
        self.cfg=AdaptiveConfig(2,min_rate_per_day=.01,max_rate_per_day=.03,association_threshold=.7)
    def store(self, cfg=None):
        return AdaptiveMemoryStore(self.path,Embedder(),cfg or self.cfg,self.clock,embedding_space='test')
    def test_piecewise_decay_importance_and_reopen(self):
        with self.store() as s:
            a=s.add('a',salience=0);self.clock.advance(timedelta(days=10));self.assertAlmostEqual(s.list_memories()[0].retention,math.exp(-.3))
            s.reinforce(a.id);strength=s.list_memories()[0].retention;imp=s.importance(a.id)
            self.clock.advance(timedelta(days=5))
            expected=strength*math.exp(-(.01+.02*(1-imp))*5)
            self.assertAlmostEqual(s.list_memories()[0].retention,expected)
        with self.store() as s:
            self.assertAlmostEqual(s.list_memories()[0].retention,expected)
            self.assertAlmostEqual(s.importance(a.id),imp)
        with self.assertRaises(ValueError): self.store(AdaptiveConfig(3))
    def test_reinforcement_graph_and_search_is_not_reinforcement(self):
        with self.store() as s:
            a=s.add('a');b=s.add('b');self.clock.advance(timedelta(days=10));before={m.id:m.retention for m in s.list_memories()}
            s.search('query',limit=1);self.assertEqual(s.importance(a.id),.5)
            s.reinforce(a.id);after={m.id:m.retention for m in s.list_memories()}
            self.assertGreater(after[a.id],before[a.id]);self.assertGreater(after[b.id],before[b.id]);self.assertLessEqual(max(after.values()),1)
            self.assertGreater(s.importance(a.id),.5)
    def test_eviction_cleans_graph_and_low_salience_decays_faster(self):
        with self.store() as s:
            a=s.add('a',salience=0);b=s.add('b',salience=1);self.clock.advance(timedelta(days=10));s.add('c')
            self.assertEqual([m.id for m in s.list_memories()],[b.id,3])
            self.assertEqual(s.db.execute('select count(*) from associations where left_id=? or right_id=?',(a.id,a.id)).fetchone()[0],0)
            with self.assertRaises(KeyError):s.reinforce(a.id)
    def test_bad_parameters(self):
        for kw in ({'direct_boost':2},{'max_neighbors':-1},{'max_rate_per_day':-.1}):
            with self.assertRaises(ValueError):AdaptiveConfig(2,**kw)

if __name__=='__main__':unittest.main()
