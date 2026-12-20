"""V38 的修正与复位测试，不启动 Isaac Sim。"""
import unittest
import torch
from rlpick.ppo.spatial import Spatial

class SpatialTest(unittest.TestCase):
    def test_center_and_initial_weights(self):
        layer=Spatial()
        draw=torch.randn(5,2,4)
        bias,commands=layer.commands(torch.randn(5,4),draw)
        self.assertTrue(torch.equal(commands,draw))
        self.assertFalse(bias.any())
        with torch.no_grad():
            layer.map.weight.normal_()
        bias,commands=layer.commands(torch.zeros(5,4),draw)
        self.assertTrue(torch.equal(commands,draw))
        self.assertFalse(bias.any())

    def test_partial_reset(self):
        layer=Spatial()
        layer.requires_grad_(False)
        layer.map.weight.fill_(1.)
        original=torch.zeros(2,2,4)
        x=torch.ones(2,4)
        bias,draw=layer.commands(x,original)
        done=torch.tensor([True,False])
        bias[done],draw[done]=layer.commands(-x[done],original[done])
        self.assertTrue(torch.equal(bias[0],-bias[1]))
        self.assertTrue(torch.equal(draw[0],-draw[1]))
        self.assertFalse(original.any())
        self.assertFalse(draw[:,0,3].any())
