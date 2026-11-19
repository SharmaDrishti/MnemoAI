import json,tempfile,unittest
from pathlib import Path
from mnemoai.bench import read_pairs,summarize_retrieval

class BenchTests(unittest.TestCase):
 def test_complete_pairs_and_incomplete_rejected(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'pairs.jsonl'
   rows=[{'question_id':'q','compact':False,'eligible':True,'session_retrieval':.5},
         {'question_id':'q','compact':True,'eligible':True,'session_retrieval':1.}]
   path.write_text(json.dumps({'question_id':'q','pair':rows})+'\n')
   self.assertEqual(summarize_retrieval(read_pairs(path))['compact']['session_retrieval'],1.)
   path.write_text(json.dumps({'question_id':'q','pair':rows[:1]})+'\n')
   with self.assertRaises(ValueError):read_pairs(path)
