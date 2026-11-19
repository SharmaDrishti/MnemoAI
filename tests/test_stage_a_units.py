import unittest
from mnemoai.stage_a_units import make_units,fully_covered

class StageAUnitsTest(unittest.TestCase):
 def setUp(self):
  self.turns=[{'role':'user','content':'I moved. Not today.'},{'role':'assistant','content':'The date was Friday.'},{'role':'user','content':'Correct!'}]
 def test_modes_preserve_roles_offsets_context_and_unique_ids(self):
  seen=set()
  for mode in ('session','turn','pair','passage'):
   values=make_units('case','s',1,'2025',self.turns,mode,context_chars=8)
   self.assertTrue(values)
   for u in values:
    self.assertNotIn(u.memory_id,seen);seen.add(u.memory_id)
    self.assertTrue(u.target_text in u.payload)
    for span in u.spans:
     original=self.turns[span.turn_index]['content']
     self.assertTrue(original[span.start:span.end] in u.payload)
     self.assertEqual(span.speaker,self.turns[span.turn_index]['role'])
  self.assertTrue(any(s.speaker=='assistant' for u in make_units('x','s',1,'2025',self.turns,'turn') for s in u.spans))
 def test_gold_labels_do_not_enter_representation(self):
  plain=[{'role':'user','content':'I like tea.'}]
  marked=[{'role':'user','content':'I like tea.','has_answer':True}]
  self.assertEqual(make_units('case','s',0,'t',plain,'passage'),make_units('case','s',0,'t',marked,'passage'))
 def test_full_turn_requires_all_characters(self):
  spans=[{'session_id':'s','occurrence':0,'turn_index':1,'start':0,'end':3},{'session_id':'s','occurrence':0,'turn_index':1,'start':3,'end':6}]
  self.assertTrue(fully_covered(spans,'s',0,1,6));self.assertFalse(fully_covered(spans,'s',0,1,7))
  self.assertFalse(fully_covered(spans,'s',1,1,6))
 def test_duplicate_source_ids_distinct_occurrence(self):
  a=make_units('q','s',0,'t',self.turns,'turn')[0];b=make_units('q','s',1,'t',self.turns,'turn')[0]
  self.assertNotEqual(a.memory_id,b.memory_id)
  c=make_units('different-case','s',0,'t',self.turns,'turn')[0]
  self.assertNotEqual(a.memory_id,c.memory_id)
