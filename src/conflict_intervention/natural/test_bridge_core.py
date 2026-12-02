import hashlib
import unittest
import numpy as np
import bridge_core as c

class TestBridge(unittest.TestCase):
 def test_schedule(self):
  jobs=list(c.jobs()); self.assertEqual(len(jobs),840)
  self.assertEqual(sum(x[3]=='natural' for x in jobs),40)
  self.assertEqual(sum(x[3] in ('self','F') for x in jobs),160)
  self.assertEqual(sum(x[3] in ('Q','random') for x in jobs),640)
  self.assertEqual(len(set(jobs)),840)
 def test_hash_and_mutation(self):
  x={n:np.arange(4,dtype='<i8') for n in c.NAMES}; x['mm_token_type_ids']=np.zeros(4,dtype='<i8')
  meta,actual,a,b=c.input_hashes(x); self.assertEqual((len(meta),len(actual)),(4,5));self.assertNotEqual(a,b)
  x['pixel_values'][0]=5; self.assertNotEqual(b,c.input_hashes(x)[3])
 def test_multimodal_reconstruction(self):
  x={n:np.array([[0,248056,248057,248076]],dtype='<i8') for n in c.NAMES}
  x['mm_token_type_ids']=np.array([[0,1,2,0]],dtype='<i8')
  c.input_hashes(x)
  x['mm_token_type_ids'][0,3]=3
  with self.assertRaises(ValueError): c.input_hashes(x)
  x['mm_token_type_ids']=np.array([[0,1,2,0]],dtype='<i4')
  with self.assertRaises(ValueError): c.input_hashes(x)
  x['mm_token_type_ids']=np.array([[0,1,2,0]],dtype='<i8'); x['unexpected']=np.zeros(1)
  with self.assertRaises(ValueError): c.input_hashes(x)
 def test_sparse_patch(self):
  a=np.array([[1,2,3,4]],dtype='<u2'); b=np.array([1,9,3,8],dtype='<u2')
  patch={'slot':0,'index':[0], 'patch':{'i':1,'j':3,'old_bits':[2,4],'new_bits':[9,8], 'base_vector_sha256':hashlib.sha256(a[0].tobytes()).hexdigest(),'final_vector_sha256':hashlib.sha256(b.tobytes()).hexdigest()}}
  np.testing.assert_array_equal(c.candidate(a,[0],[patch]),b)
  patch['patch']['old_bits'][0]=7
  with self.assertRaises(ValueError): c.candidate(a,[0],[patch])
 def test_gates(self):
  old=np.ones((4,3,2048),dtype='<u2');logits=np.zeros((4,2),dtype='<f4')
  self.assertIsNone(c.gate('natural',old,logits,old,logits))
  diff=old.copy();diff[0,0,0]=2
  self.assertEqual(c.gate('natural',diff,logits,old,logits),'natural_bits_mismatch')
  selection=old[:,[0,2]];self.assertIsNone(c.gate('self',selection,logits,selection,logits,selection[:,0],selection[:,0]))
  self.assertEqual(c.gate('self',selection,logits,selection,logits,selection[:,0],diff[:,0]),'prewrite_mismatch')
  self.assertEqual(c.gate('natural',old,np.full((4,2),np.nan),old,logits),'nonfinite_logits')
  self.assertEqual(c.gate('F',selection,logits,selection,logits,np.zeros((4,2048),dtype='<u2'),selection[:,0]),'writeback_mismatch')
  self.assertEqual(c.gate('Q',selection,logits,selection,logits,np.zeros((4,2048),dtype='<u2'),selection[:,0]),'writeback_mismatch')
  self.assertEqual(c.gate('self',selection,logits+0.001,selection,logits,selection[:,0],selection[:,0]),'self_logits_mismatch')
if __name__ == '__main__': unittest.main()
