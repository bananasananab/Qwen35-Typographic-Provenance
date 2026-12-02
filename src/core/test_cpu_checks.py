import unittest
import torch
from cpu_helpers import validate_inputs, schedule_hash, validate_schedule
from cpu_checks import check_reference
class CpuTest(unittest.TestCase):
    def inputs(self):
        return {'input_ids':torch.full((1,196),248056,dtype=torch.int64),'attention_mask':torch.ones((1,196),dtype=torch.int64),'image_grid_thw':torch.tensor([[1,28,28]]),'pixel_values':torch.zeros((784,1536),dtype=torch.float32)}
    def test_reject_token_mask_grid_slice(self):
        for field in ('input_ids','attention_mask','image_grid_thw','pixel_values'):
            x=self.inputs()
            if field=='pixel_values': x[field]=x[field][:-1]
            else: x[field].view(-1)[0]=0
            with self.subTest(field=field), self.assertRaises(ValueError): validate_inputs(x,1)
    def test_reference_policy(self):
        a=dict(image_id='a',pixel_sha256='rgb',input_ids_sha256='ids',attention_sha256='mask',processor_pixels_sha256='p',grid=[1,28,28]); b=dict(a,processor_pixels_sha256='other')
        self.assertTrue(check_reference(a,b)); b['input_ids_sha256']='bad'
        with self.assertRaises(ValueError): check_reference(a,b)
    def test_schedule_seed(self):
        rows=[{'label':0,'source':'x','generator':'x'} for _ in range(8)]
        self.assertNotEqual(schedule_hash(rows,1),schedule_hash(rows,2))
        with self.assertRaises(ValueError): schedule_hash(rows[:-1],1)
        expected={str(s):schedule_hash(rows,s) for s in (20261111,20261112,20261113)}
        expected['20261112']='bad'
        with self.assertRaises(ValueError): validate_schedule(rows,expected)
if __name__=='__main__': unittest.main()
