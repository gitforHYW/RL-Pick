"""长动作在多环境复位、探索关停及 PPO 更新时应满足的约束。"""
import unittest
from types import SimpleNamespace
import torch
from rlpick.ppo.persistent import Persistent, Memory, improve


class PersistentTests(unittest.TestCase):
    def test_independent_memory(self):
        env = SimpleNamespace(action_scale=torch.ones(6),num_envs=2)
        net = SimpleNamespace(actor=lambda x:x[:,:15])
        memory = Memory(env)
        x=torch.zeros(2,97)
        x[:,6:15]=.3
        draw=torch.zeros(2,2,4)
        draw[:,1,3]=-.7
        original=memory.action(env,net,x,draw)
        x[0,-2]=1.
        x[:,6:15]=.6
        cmd=memory.action(env,net,x,draw)
        self.assertTrue(torch.equal(cmd[0,6:],original[0,6:]))
        self.assertTrue(torch.equal(cmd[1],net.actor(x).tanh()[1]))
        x[0,-1]=1.
        self.assertLess(memory.action(env,net,x,draw)[0,6].item(),0.)
        x[0,-2:]=0.
        self.assertTrue(torch.equal(memory.action(env,net,x,draw),net.actor(x).tanh()))

    def test_ppo_updates_only_observed_events(self):
        torch.manual_seed(928)
        policy=Persistent()
        x=policy.sample(512,True)
        valid=torch.zeros(512,2,dtype=torch.bool)
        valid[:,0]=True
        improve(policy,x,valid,x[:,:,1])
        self.assertGreater(policy.mean[0,1].item(),0.)
        self.assertTrue((policy.mean[1]==0).all())
        self.assertTrue((policy.sample(3,False)==policy.mean).all())
