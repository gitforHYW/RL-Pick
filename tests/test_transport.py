"""抓放分项和防刷分测试。"""
import unittest
import torch
from rlpick.envs.transport import Transport,slide_cost
from rlpick.envs.opposition import opposition

class TransportTests(unittest.TestCase):
    def setUp(self):
        self.base=torch.tensor([[.33,0.,.024]])
        self.t=Transport(self.base)
        self.t.reset(slice(None),self.base)

    def step(self,x,z=.127,held=True,passed=False,speed=0.):
        p=torch.tensor([[x,0.,z]])
        r=dict.fromkeys(['reach','fingers','grip','lift','posture'],torch.ones(1))
        r['success']=torch.tensor([8.*passed])
        end=self.t.step(r,torch.tensor([passed]),torch.tensor([held]),p,self.base,
                        p[:,2]-.024,p,torch.full_like(p,.024),torch.tensor([.1045,.132]),
                        .078,.026,torch.full((1,4),float(held)),torch.full((1,6),speed))
        return r,bool(end)

    def test_once_and_place(self):
        r,end=self.step(.33,passed=True)
        self.assertFalse(end)
        self.assertEqual(r['lift_bonus'],8.)
        self.assertEqual(r['carry'],0.)
        r,_=self.step(.18,passed=True)
        self.assertEqual(r['lift_bonus'],0.)
        self.assertGreater(r['carry'],10.)
        self.step(.25)
        self.assertEqual(self.step(.18)[0]['carry'],0.)
        r,_=self.step(0.)
        self.assertEqual(r['over_bin'],8.)
        self.assertEqual(self.step(0.)[0]['over_bin'],0.)
        self.assertEqual(self.step(0.,held=False)[0]['release'],4.)
        for _ in range(10):
            self.assertFalse(self.step(0.,.05,False,speed=.1)[1])
        for i in range(8):
            r,end=self.step(0.,.05,False)
            self.assertEqual(end,i==7)
            self.assertEqual(r['place'],40. if i==7 else 0.)
        self.t.reset(slice(None),self.base)
        self.assertFalse(self.t.over.any() or self.t.lifted.any() or self.t.settled.any())

    def test_far_carry(self):
        self.step(.50,passed=True)
        r,_=self.step(.46)
        self.assertGreater(r["carry"],0.)
        last,_=self.step(0.)
        self.assertAlmostEqual(float(r["carry"]+last["carry"]),24.,places=4)

    def test_no_throw_or_push(self):
        self.step(.33,passed=True)
        for _ in range(12):
            r,end=self.step(0.,.05,False)
            self.assertFalse(end)
            self.assertEqual(sum(r[k] for k in ('carry','over_bin','release','place')),0.)
        self.step(0.,passed=True)
        self.step(.18,held=False)
        for _ in range(12):
            self.assertFalse(self.step(0.,.05,False)[1])

    def test_slide(self):
        x=torch.tensor([.001,.001,.001,.001,0.,.001])
        offset=torch.tensor([.01,.025,.05,.30,.3,.3])
        cost=slide_cost(x,offset,torch.zeros_like(x),torch.tensor([0,0,0,0,0,1]).bool())
        self.assertTrue((cost[:2]==0).all())
        self.assertGreater(cost[2],0.)
        self.assertEqual(cost[2],cost[3])
        self.assertEqual(cost[4],0.)
        self.assertAlmostEqual(float(cost[5]),float(cost[3])*.2)

    def test_adjacent(self):
        rel=torch.tensor([[[0.,.04,0.],[.04,0.,0.],[0.,.04,0.],[0.,.04,0.]]])
        dirs=-rel/.04
        self.assertAlmostEqual(float(opposition(rel,dirs,4)[0]/opposition(rel,dirs)[0]),.125)

    def test_retention_cap_and_drop(self):
        self.t.retention = True
        total = sum(float(self.step(.33, passed=True)[0]["hold"]) for _ in range(100))
        self.assertAlmostEqual(total, 1.2)
        losses = [float(self.step(.33,.024,False)[0]["drop"]) for _ in range(5)]
        self.assertEqual(losses, [0,0,-2,0,0])
        self.t.reset(slice(None), self.base)
        self.assertFalse(self.t.dropped.any() or self.t.held_steps.any())

    def test_release_without_drop_cost(self):
        self.t.retention = True
        self.step(.33, passed=True)
        self.assertEqual(self.step(0.)[0]["hold"], 0.)
        for _ in range(6):
            self.assertEqual(self.step(0.,.06,False,speed=-.3)[0]["drop"], 0.)

    def test_guard(self):
        from rlpick.ppo.retention import Retention
        net = torch.nn.Linear(1,1)
        opt = torch.optim.Adam(net.parameters())
        result = dict(lift_rate=.75,grasp_rate=.9,over_rate=0.,place_rate=0.)
        guard = Retention(net,opt,result,0)
        saved = net.weight.detach().clone()
        net(torch.ones(1,1)).sum().backward()
        opt.step()
        self.assertTrue(guard.check(net,opt,dict(result,lift_rate=.6),1))
        self.assertTrue(torch.equal(saved,net.weight))
        self.assertFalse(opt.state)
