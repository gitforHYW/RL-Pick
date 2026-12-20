import unittest
import torch
from rlpick.envs.opposition import directed_potential, opposition, pad_directions


class OrientationTests(unittest.TestCase):
    def test_inward_outward_and_sideways(self):
        rel = torch.zeros(1,4,3)
        rel[:,:,0] = torch.tensor([.04,-.04,.04,.04])
        inward = -rel/.04
        self.assertGreater(opposition(rel,inward)[0].item(),.5)
        self.assertEqual(opposition(rel,-inward)[0].item(),0.)
        self.assertEqual(opposition(rel.abs(),inward)[0].item(),0.)
        self.assertTrue(torch.isfinite(opposition(rel*0,inward)[0]).all())
        self.assertEqual(directed_potential(torch.tensor([.11]),rel,inward).item(),0.)
        self.assertGreater(directed_potential(torch.zeros(1),rel,inward).item(),0.)

    def test_xyzw(self):
        q=torch.tensor([[[0.,0.,1.,0.]]])
        torch.testing.assert_close(pad_directions(q,torch.tensor([[1.,0.,0.]])),torch.tensor([[[-1.,0.,0.]]]))
