import unittest
from mnemoai.evaluation import paired_bootstrap, retrieval_metrics

class EvaluationTests(unittest.TestCase):
    def test_metrics(self):
        m=retrieval_metrics(['x','a','b'],{'a','b'})
        self.assertEqual(m['recall_at_1'],0)
        self.assertEqual(m['recall_at_5'],1)
        self.assertEqual(m['mrr'],.5)
        self.assertGreater(m['ndcg_at_5'],0)
        self.assertLess(m['ndcg_at_5'],1)
    def test_bootstrap_paired(self):
        result=paired_bootstrap([1,2,3],[0,1,2],seed=1,samples=100)
        self.assertEqual(result['mean_difference'],1)
        self.assertEqual(result['lower_2_5_percent'],1)
        self.assertEqual(result['upper_97_5_percent'],1)
