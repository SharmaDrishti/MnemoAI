import unittest
from mnemoai.granularity import units, sentence_spans
from mnemoai.sleep import SleepSource,propose,retrieve_proposals

class GranularityTests(unittest.TestCase):
 def test_offsets_provenance_and_first_last(self):
  turns=[{'role':'user','content':'I live in Miami. I like tea. I work at FIU.'}]
  result=units('s1','2025-01-01',turns,'extractive')
  self.assertEqual([u.text for u in result],['I live in Miami.','I work at FIU.'])
  for u in result:
   span=u.spans[0];self.assertEqual(turns[0]['content'][span.start:span.end],u.text);self.assertEqual(span.session_id,'s1');self.assertEqual(span.role,'user')
 def test_newlines_preserve_both_pieces(self):
  text='first line\nsecond line'
  self.assertEqual([text[a:b] for a,b in sentence_spans(text)],['first line','second line'])
 def test_sleep_reports_false_merges_and_never_fetches_archives(self):
  original=[SleepSource('a','I live in Miami in 2024.',(1,0),{'turn':1}),SleepSource('b','I do not live in Miami in 2025.',(.999,.01),{'turn':2}),SleepSource('c','I live in Miami in 2024.',(1,0),{'turn':3})]
  proposals=propose(original,.95)
  self.assertEqual(len(proposals),1);self.assertEqual(proposals[0]['exactly_preserved_source_ids'],['a','c'])
  returned=retrieve_proposals((1,0),proposals)
  self.assertNotIn('2025',returned[0]['text']);self.assertEqual(len(original),3)

 def test_sleep_does_not_call_similarity_exact_fidelity(self):
  samples=[('paid $40','paid $400'),('likes coffee','does not like coffee'),('moved in 2023','moved in 2024')]
  for a,b in samples:
   groups=propose([SleepSource('a',a,(1.,0.),{}),SleepSource('b',b,(1.,0.),{})],.95)
   self.assertEqual(groups[0]['exactly_preserved_source_ids'],['a'])
   self.assertNotEqual(a,b)
