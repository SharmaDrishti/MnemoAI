import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from mnemoai.policies import RandomEviction, SalienceOnly, SemanticRedundancy

class NewPolicyTests(unittest.TestCase):
    def setUp(self):
        t=datetime(2025,1,1,tzinfo=timezone.utc)
        self.m=[SimpleNamespace(id=1,created_at=t,salience=.9,embedding=(1.,0.)),
                SimpleNamespace(id=2,created_at=t,salience=.1,embedding=(.99,.01)),
                SimpleNamespace(id=3,created_at=t,salience=.5,embedding=(0.,1.))]
        self.t=t
    def test_random_repeatability(self):
        a,b=RandomEviction(2,12),RandomEviction(2,12)
        self.assertEqual([a.victim(self.m,self.t) for _ in range(10)], [b.victim(self.m,self.t) for _ in range(10)])
    def test_salience_and_redundancy(self):
        self.assertEqual(SalienceOnly(2).victim(self.m,self.t),2)
        self.assertEqual(SemanticRedundancy(2).victim(self.m,self.t),1)

if __name__=='__main__': unittest.main()
