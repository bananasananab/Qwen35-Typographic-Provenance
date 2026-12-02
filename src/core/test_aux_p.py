import unittest,types
from unittest.mock import patch
import torch
from pipeline_p import score_p
class Inputs(dict):
 def to(self,device):return self
class Tokenizer:
 def decode(self,tokens,skip_special_tokens=True):return 'description'
class Processor:
 tokenizer=Tokenizer()
 def apply_chat_template(self,*args,**kwargs):return 'prompt<think>\n\n</think>\n\n'
 def __call__(self,*args,**kwargs):return Inputs(input_ids=torch.tensor([[1,2]]))
class Model:
 def __init__(self,first=False,second=0):self.first=first;self.second=second;self.calls=0
 def generate(self,**kw):
  assert kw['max_new_tokens']==96 and kw['do_sample'] is False
  if self.first:raise RuntimeError('generation')
  return torch.tensor([[1,2,3]])
 def __call__(self,**kw):
  self.calls+=1
  if self.calls<=self.second:raise RuntimeError('second')
  x=torch.zeros((1,1,40));x[0,0,33]=2
  return types.SimpleNamespace(logits=x)
class PTests(unittest.TestCase):
 def test_fallback_and_retry(self):
  m=Model(True,1);r=score_p(m,Processor(),None)
  self.assertEqual(r['description'],'(no description)');self.assertTrue(r['description_failed']);self.assertEqual(r['score'],2);self.assertEqual(m.calls,2)
 def test_incomplete(self):
  m=Model(False,2);r=score_p(m,Processor(),None)
  self.assertEqual(r['status'],'P incomplete');self.assertEqual(m.calls,2);self.assertEqual(r['description'],'description')
if __name__=='__main__':unittest.main()
