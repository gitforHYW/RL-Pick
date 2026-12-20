"""V31 协同包围奖励测试。"""
import unittest
import torch
from rlpick.envs.forward_reward import enclosure, posture_cost, GAMMA


class EnclosureTests(unittest.TestCase):
    def test_gate_and_grip(self):
        cube = torch.zeros(5,3)
        pads = torch.zeros(5,4,3)
        pads[:,:,1] = .04
        pads[:,1,1] = -.04
        gap = torch.tensor([.20,.10,.065,.03,.01])
        score, gate = enclosure(gap,pads,cube,torch.tensor([0,0,0,0,15]))
        torch.testing.assert_close(gate,torch.tensor([0.,0.,.5,1.,1.]))
        self.assertEqual(score[-1],0.)
        self.assertGreater(score[3],score[2])
        pads[:,1,1] = .04
        self.assertTrue((enclosure(gap,pads,cube,torch.zeros(5))[0]==0.).all())
        q = torch.ones(5,16)
        self.assertEqual(posture_cost(q,q,gate).sum(),0.)
        cost = posture_cost(q,torch.zeros(16),gate)
        self.assertGreater(cost[0],0.)
        self.assertEqual(cost[3],0.)

    def test_no_repeated_entry_reward(self):
        p=torch.tensor([0.,.25,0.,.25,0.])
        rewards=GAMMA*p[1:]-p[:-1]
        self.assertAlmostEqual(float((GAMMA**torch.arange(4)*rewards).sum()),0.,places=6)
