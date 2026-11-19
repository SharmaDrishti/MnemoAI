import importlib.util
import unittest
from mnemoai.learned_importance import LearnedImportance,FEATURES,feature_vector

spec=importlib.util.spec_from_file_location('turns','scripts/research_turn_retrieval.py')
turns=importlib.util.module_from_spec(spec);spec.loader.exec_module(turns)

class ResearchTests(unittest.TestCase):
 def test_learned_scores_are_bounded_and_transparent(self):
  model=LearnedImportance((1,0,0,0,0,0,0))
  self.assertEqual(model.score('I prefer tea'),1)
  self.assertEqual(model.score('the sky is blue'),0)
  self.assertEqual(len(feature_vector('x')),len(FEATURES))
  with self.assertRaises(ValueError):LearnedImportance((0,)*7)
 def test_bm25_prefers_term_match(self):
  scores=turns.bm25('orchid', ['a yellow orchid','a plain bicycle'])
  self.assertGreater(scores[0],scores[1])
