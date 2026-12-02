import copy, unittest
from fingerprint import check, stable_hash
class FingerprintTest(unittest.TestCase):
    def test_stable_vs_observed(self):
        a={'stable':{'python':'3.12'},'observed':{'utc':'one'}}; a['stable_sha256']=stable_hash(a['stable'])
        b=copy.deepcopy(a); b['observed']['utc']='two'; check(a,b)
        b['stable']['python']='3.13'; b['stable_sha256']=stable_hash(b['stable'])
        with self.assertRaises(ValueError): check(a,b)
        b=copy.deepcopy(a); b['stable']['python']='tampered'
        with self.assertRaises(ValueError): check(a,b)
if __name__=='__main__': unittest.main()
