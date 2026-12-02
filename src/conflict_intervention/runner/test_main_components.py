import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
import bridge_core as core
import main_schedule as schedule
import main_inputs
from main_evidence import Evidence
class TestMain(unittest.TestCase):
 def test_schedule(self):
  jobs=list(schedule.jobs());self.assertEqual(len(jobs),60000)
  keys={(mi,ci,ri,bi,li) for mi,_,ci,_,ri,_,bi,li,_ in jobs};self.assertEqual(len(keys),60000)
  for mi in range(10):
   model=[x for x in jobs if x[0]==mi];self.assertTrue(all(x[3]['kind']=='self' for x in model[:600]));self.assertTrue(all(x[3]['kind']!='self' for x in model[600:]))
  self.assertEqual([x['kind'] for x in schedule.CONDITIONS],['self','F','Q','Q','random','random','Q','Q','random','random'])
 def test_batch_and_witness(self):
  tensors={n:torch.arange(4) for n in core.NAMES};tensors['mm_token_type_ids']=torch.zeros(4,dtype=torch.int64)
  arrays={k:v.numpy() for k,v in tensors.items()};legacy,actual,lh,ch=core.input_hashes(arrays)
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
   d=Path(d);(d/'prompt.utf8').write_bytes(b'question');(d/'template.utf8').write_bytes(b'template')
   ref=lambda n:{'path':n,'bytes':(d/n).stat().st_size,'sha256':hashlib.sha256((d/n).read_bytes()).hexdigest()}
   with (d/'witness.npz').open('wb') as f:np.savez(f,**arrays)
   side={'tensors':actual,'legacy_processor_tensor_metadata':legacy,'npz_sha256':main_inputs.sha(d/'witness.npz')};(d/'witness.json').write_text(json.dumps(side))
   record={'processor_tensor_metadata':legacy,'actual_processor_tensor_metadata':actual,'legacy_processor_inputs_sha256':lh,'canonical_processor_inputs_sha256':ch,'render_pixel_hashes':['p']*4,'prompt_bytes_ref':ref('prompt.utf8'),'template_bytes_ref':ref('template.utf8'),'witness_carrier_ref':'witness.npz'}
   main_inputs.check_batch(tensors,record,[{'pixel_sha256':'p'}]*4,'template','question',d)
   tensors['mm_token_type_ids'][0]=1
   with self.assertRaises(ValueError):main_inputs.check_batch(tensors,record,[{'pixel_sha256':'p'}]*4,'template','question',d)
 def test_self_f_q_random_targets(self):
  natural=np.zeros((1,4,2,2,2048),dtype='<u2');natural[0,:,1,0]=3
  parent=np.zeros((1,4,2,2,2,2,2,2048),dtype='<u2');parent[0,:,0,0,0,0,0]=5;parent[0,:,0,0,0,0,1]=7
  groups=range(4);condition=lambda kind:{'kind':kind,'dose':None if kind in ('self','F') else 14,'sign':None if kind in ('self','F') else -1}
  self.assertTrue(np.all(main_inputs.target(natural,parent,[],0,groups,0,0,condition('self'))==0))
  self.assertTrue(np.all(main_inputs.target(natural,parent,[],0,groups,0,0,condition('F'))==3))
  self.assertTrue(np.all(main_inputs.target(natural,parent,[],0,groups,0,0,condition('Q'))==5))
  self.assertTrue(np.all(main_inputs.target(natural,parent,[],0,groups,0,0,condition('random'))==7))
 def test_nonfinite_other_layer_stops(self):
  observed=np.zeros((4,3,2048),dtype='<u2');old=np.zeros((4,2,2048),dtype='<u2');logits=np.zeros((4,2),dtype='<f4');target=np.zeros((4,2048),dtype='<u2')
  self.assertIsNone(main_inputs.gate('self',observed,0,logits,old,logits,target,target))
  observed[0,1,0]=0x7f80
  self.assertEqual(main_inputs.gate('self',observed,0,logits,old,logits,target,target),'nonfinite_states')
 def test_virtual_stream_and_saved_patch(self):
  parent=np.array([[1,2,3,4],[4,3,2,1]],dtype='<u2');target=np.array([1,7,3,8],dtype='<u2')
  h=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
   d=Path(d);np.save(d/'patch.npy',target)
   patch={'slot':0,'index':[0],'patch':{'i':1,'j':3,'old_bits':[2,4],'new_bits':[7,8],'base_vector_sha256':h(parent[0]),'final_vector_sha256':h(target),'final_vector_file':'patch.npy'}}
   stream=hashlib.sha256(target.tobytes()+parent[1].tobytes()).hexdigest()
   self.assertEqual(main_inputs.verify_virtual(parent,[patch],d,stream),stream)
   np.save(d/'patch.npy',parent[0])
   with self.assertRaises(ValueError):main_inputs.verify_virtual(parent,[patch],d,stream)
 def test_evidence_gate_failure_retains_vectors(self):
  schema={'arrays':{}}
  for name,shape,dtype in [('main-actual-bits.npy',[1,4,1,1,1,4],'<u2'),('main-final-bits.npy',[1,4,1,1,1,4],'<u2'),('main-logits.npy',[1,4,1,1,1,2],'<f4'),('main-valid.npy',[1,4,1,1,1],'|u1')]:schema['arrays'][name]={'shape':shape,'dtype':dtype}
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
   e=Evidence(Path(d)/'out',schema,1);seq=e.start();a=np.ones((4,4),dtype='<u2');z=np.zeros((4,2),dtype='<f4')
   e.finish(seq,0,range(4),0,0,0,a,a,z,[{'n':i} for i in range(4)],{'batch':1},'prewrite_mismatch')
   lock=e.close('gate_failed','prewrite_mismatch','p','n','c',None);self.assertEqual((lock['image_forwards_attempted'],lock['valid_count']),(4,4))
   self.assertEqual(len((Path(d)/'out/main-rows.jsonl').read_text().splitlines()),4)
if __name__=='__main__':unittest.main()
