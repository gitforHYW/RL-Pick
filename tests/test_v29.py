"""V29 手部指令和四指独立计分的回归测试。"""
import unittest
import torch
from rlpick.envs.policy_io import absolute_finger_targets, JOINT_CHANNELS, ANGLE_MINUS, ANGLE_PLUS
from rlpick.envs.forward_reward import finger_record_progress


class HandTests(unittest.TestCase):
    def test_no_drift_and_release(self):
        channels = torch.tensor(JOINT_CHANNELS)
        low, high = torch.tensor(ANGLE_MINUS), torch.tensor(ANGLE_PLUS)
        neutral = torch.tensor([0.,.15,.2,.12]*3+[.32,0.,.15,.1])
        q = neutral.repeat(3,1)
        actions = torch.tensor([.2,1.,-1.])[:,None].expand(3,9)
        for _ in range(372):
            new = absolute_finger_targets(actions,q,channels,neutral,low,high)
            self.assertLessEqual(float((new-q).abs().max()),.120001)
            q = new
        torch.testing.assert_close(q,torch.stack([neutral+.2*(high-neutral),high,low]))
        for _ in range(100):
            q = absolute_finger_targets(actions*0,q,channels,neutral,low,high)
        torch.testing.assert_close(q,neutral.expand_as(q))

    def test_per_finger_records(self):
        cube = torch.zeros(2,3)
        pads = torch.zeros(2,4,3)
        pads[:,:,0] = .10
        best = torch.full((2,4),.1)
        for i in range(4):
            pads[0,i,0] = .09
            reward,best = finger_record_progress(best,pads,cube)
            torch.testing.assert_close(reward,torch.tensor([.01,0.]))
            pads[0,i,0] = .12
            reward,best = finger_record_progress(best,pads,cube)
            self.assertFalse(reward.any())
            pads[0,i,0] = .09
            reward,best = finger_record_progress(best,pads,cube)
            self.assertFalse(reward.any())

    def test_v30_mapping(self):
        from rlpick.envs.policy_io import remap_grasp_channels
        x = torch.tensor([-1.,-.2,0.,.1,.35,.6,1.])[:,None].repeat(1,9)
        out = remap_grasp_channels(x)
        torch.testing.assert_close(out[:,1:8],x[:,1:8])
        torch.testing.assert_close(out[:3],x[:3])
        torch.testing.assert_close(out[-1],x[-1])
        torch.testing.assert_close(out[4,[0,8]],torch.tensor([.95,.90]))
        self.assertTrue((out.diff(dim=0)>0).all())
