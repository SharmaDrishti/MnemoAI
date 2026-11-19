import tempfile
import unittest
import subprocess
import sys
from pathlib import Path
from mnemoai import MnemoCore,BudgetError

class FakeEncoder:
 def embed(self,text):
  value=text.casefold()
  return [1.0,0.0] if ('mango' in value or 'fruit' in value) else [0.0,1.0]

class PublicCoreTests(unittest.TestCase):
 def make(self,**kwargs):return MnemoCore(active_bytes=80,total_bytes=400000,embedder=FakeEncoder(),encoder_id='fake-v1',**kwargs)
 def test_add_search_metadata_confirm_and_delete(self):
  with self.make(reinforcement=True) as memory:
   first=memory.add('My favorite fruit is mango.',{'source':'chat'})
   memory.add('My office printer is noisy.')
   result=memory.search('favorite fruit')
   self.assertIn(first,[r.id for r in result.results])
   self.assertEqual(next(r.metadata for r in result.results if r.id==first),{'source':'chat'})
   memory.confirm_use(first)
   self.assertEqual(memory.inspect(first)['recalls'],1)
   memory.delete(first)
   self.assertNotIn(first,[r.id for r in memory.search('favorite fruit').results])
   with self.assertRaises(KeyError):memory.inspect(first)
 def test_snapshot_restart_preserves_metadata_and_options(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'mem.sqlite'
   with self.make(admission='lfu',decay=True,recovery=False,reversible=False,separate_strength=False,
                  archive_policy='strength',reinforcement=True,associations=True,temporal=False,
                  compact_dormant=False) as memory:
    identity=memory.add('I enjoy mango.',{'source':'test'});memory.save(path)
   with self.assertRaises(ValueError):MnemoCore.load(path,embedder=FakeEncoder(),encoder_id='wrong')
   with MnemoCore.load(path,embedder=FakeEncoder(),encoder_id='fake-v1') as restored:
    self.assertEqual(restored.inspect(identity)['metadata'],{'source':'test'})
    self.assertEqual(restored.options['admission'],'lfu')
    self.assertFalse(restored.options['recovery'])
    self.assertFalse(restored.options['reversible'])
    self.assertFalse(restored.options['separate_strength'])
    self.assertEqual(restored.options['archive_policy'],'strength')
    self.assertTrue(restored.options['reinforcement'])
    self.assertTrue(restored.options['associations'])
    self.assertFalse(restored.options['temporal'])
    self.assertFalse(restored.options['compact_dormant'])
    self.assertTrue(restored.options['decay'])
    self.assertTrue(restored.search('mango').results)
 def test_invalid_inputs_and_budget_failure_roll_back(self):
  with self.assertRaises(ValueError):self.make(admission='bad')
  with self.assertRaises(ValueError):MnemoCore(active_bytes=True,total_bytes=400000,embedder=FakeEncoder(),encoder_id='fake-v1')
  with self.make() as memory:
   saved=memory.add('I enjoy mango.')
   before=memory.stats()
   with self.assertRaises(BudgetError):memory.add('Other note',{'oversized':'x'*500000})
   self.assertEqual(memory.inspect(saved)['text'],'I enjoy mango.')
   self.assertEqual(memory.stats(),before)
   with self.assertRaises(ValueError):memory.add('')
   with self.assertRaises(ValueError):memory.search('')
 def test_snapshot_reopens_in_a_new_python_process(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'restart.sqlite'
   with self.make(recovery=False) as memory:
    identity=memory.add('I enjoy mango.',{'from':'restart'});memory.save(path)
   code='''from mnemoai import MnemoCore
class Encoder:
 def embed(self,text): return [1.0,0.0]
import sys
with MnemoCore.load(sys.argv[1],embedder=Encoder(),encoder_id="fake-v1") as m:
 assert m.inspect(sys.argv[2])["metadata"]=={"from":"restart"}
 assert m.options["recovery"] is False
 print("restart-ok")
'''
   result=subprocess.run([sys.executable,'-c',code,str(path),identity],capture_output=True,text=True,check=True)
   self.assertIn('restart-ok',result.stdout)
 def test_deleted_source_is_absent_from_next_snapshot(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'deleted.sqlite'
   with self.make() as memory:
    identity=memory.add('ultraunique MangoZZZZ private text')
    memory.delete(identity);memory.save(path)
   self.assertNotIn(b'ultraunique MangoZZZZ private text',path.read_bytes())
   with MnemoCore.load(path,embedder=FakeEncoder(),encoder_id='fake-v1') as restored:
    self.assertEqual(restored.search('MangoZZZZ').results,[])
