import unittest
from mnemoai.stage_a_correction import windows,coverage,clipped_spans,retrieve

class CorrectionTests(unittest.TestCase):
 def test_utf8_windows_roundtrip_and_budget(self):
  text=('Málaga ☕ and tea. '*200)
  pieces=windows(text,43);self.assertEqual(''.join(p[2] for p in pieces),text)
  self.assertTrue(all(len(p[2].encode())<=43 for p in pieces))
 def test_whitespace_normalization_preserves_sensitive_characters(self):
  text='No  café 2024'
  self.assertTrue(coverage(text,[(0,2),(4,8),(9,13)])['normalized'])
  for removed in (0,4,9,12):
   c=coverage(text,[(0,removed),(removed+1,len(text))]);self.assertFalse(c['normalized'])
  self.assertFalse(coverage(text,[(0,2),(4,8),(9,13)])['strict'])
 def test_retrieval_cannot_read_evicted_text(self):
  rows=[{'seq':0,'memory_id':'a','payload':'Current fact only','embedding':'[[1,0]]','spans':[]}]
  result,_,_=retrieve(rows,'secret',[1,0]);self.assertEqual(len(result),1);self.assertNotIn('secret',result[0]['text'])
 def test_clipped_mapping(self):
  frag={'start':3,'end':6,'row':{'spans':[{'start':10,'end':16,'payload_start':1,'payload_end':7,'session_id':'s','occurrence':0,'turn_index':0}]}}
  span=clipped_spans(frag)[0];self.assertEqual((span['start'],span['end']),(12,15))
 def test_oversized_retained_parent_returns_relevant_window(self):
  text='ordinary filler '*700+'uniquekeyword relevant information'
  row={'seq':0,'memory_id':'long','payload':text,'embedding':'[[1,0]]','spans':[]}
  result,used,_=retrieve([row],'uniquekeyword',[1,0])
  self.assertGreater(len(text.encode()),8000)
  self.assertLessEqual(used,8000)
  self.assertTrue(any('uniquekeyword' in part['text'] for part in result))
