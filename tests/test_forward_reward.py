"""传感器注入测试。只验证计分逻辑，不将构造输入当成真实 PhysX 轨迹。"""
import unittest
import torch
from rlpick.envs.forward_reward import Score, weighted, GAMMA


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.score = Score(1,'cpu')
        self.zero = torch.zeros(1)
        self.base = torch.tensor([[0.,0.,.024]])
        self.score.reset(slice(None), self.base, self.zero+.08, self.zero+.06)

    def step(self, gap=.08, pair=.06, height=0., table=0., grip='none', axis=0.):
        vec = torch.zeros(1,4,3)
        if grip != 'none':
            vec[0,1,0] = 1.
        if grip == 'opposed':
            vec[0,0,0] = -1.
        if grip == 'adjacent':
            vec[0,0,1] = 1.
        a = torch.zeros(1,15)
        a[:,0] = axis
        cube=self.base.clone()
        cube[:,2]+=height
        features, passed, fail, contact, verified = self.score.step(
            self.zero+gap,self.zero+pair,cube,self.zero+height,vec,self.zero+table,a)
        return weighted(features),bool(passed),bool(fail)

    def test_cycle(self):
        score=0.
        for t in range(200):
            r,_,_=self.step(gap=.02 if t%2==0 else .08)
            score+=float(sum(r.values()))*GAMMA**t
        self.assertAlmostEqual(score,0.,places=5)

    def test_false_contacts(self):
        for kind,table in [('none',0.),('one',0.),('adjacent',0.),('opposed',6.)]:
            for _ in range(18):
                r,ok,_=self.step(height=.12,grip=kind,table=table)
                self.assertFalse(ok)
                self.assertEqual(float(r['grip']),0.)

    def test_drop_and_retry(self):
        for _ in range(20):
            self.step(grip='opposed',height=.09)
        r,ok,_=self.step()
        self.assertFalse(ok)
        self.assertLess(float(r['lift']+r['grip']),-5.)
        for t in range(15):
            _,ok,_=self.step(grip='opposed',height=.11)
            self.assertEqual(ok,t==14)

    def test_fall_collision_and_reversal(self):
        self.step(axis=1.)
        r,ok,fail=self.step(height=-.07,table=80.,axis=-1.)
        self.assertTrue(fail and not ok)
        self.assertEqual(float(r['fall']),-1.)
        self.assertEqual(float(r['collision']),0.)
        self.assertLess(float(r['jerk']),0.)

    def test_course_and_reset(self):
        from rlpick.envs.forward_reward import ForwardCourse, achievements
        course=ForwardCourse()
        self.assertEqual(course.sample(torch.arange(6)).tolist(),[0]*6)
        for level,rate in enumerate([.8,.6]):
            self.assertEqual(course.level,level)
            self.assertFalse(course.advance(rate-.001))
            self.assertTrue(course.advance(rate))
        self.assertEqual(course.sample(torch.arange(6)).sum().item(),0)
        self.assertFalse(course.advance(1.))
        for _ in range(15):
            self.step(grip='opposed')
        false=self.zero.bool()
        self.assertEqual(achievements(self.score,false,false).tolist(),[[True,True,False]])
        self.step()
        self.assertFalse(achievements(self.score,false,false).any())
        self.setUp()
        for _ in range(6):
            self.step(gap=.005,pair=.01)
        self.assertEqual(achievements(self.score,false,false).tolist(),[[True,False,False]])

    def test_only_home(self):
        from rlpick.envs.forward_reward import ForwardCourse
        for training in (True,False):
            course=ForwardCourse(training)
            for course.level in range(len(course.NAMES)):
                for rows in (torch.arange(128),torch.tensor([1,4,8]),torch.arange(0)):
                    self.assertTrue((course.sample(rows)==0).all())
                self.assertEqual(course.home_fraction,1.)
                self.assertEqual(180+course.EXTRA[course.level],372)

    def test_pause_below_threshold(self):
        # 只差一毫米的持续夹持，不能靠拖时间得到超过真成功的折扣回报。
        for height,steps in [(.099,372),(.10,15)]:
            self.setUp()
            total=0.
            for i in range(steps):
                r,ok,_=self.step(height=height,grip='opposed')
                total+=float(sum(r.values()))*GAMMA**i
            if height<.1:
                self.assertFalse(ok)
                partial=total
            else:
                self.assertTrue(ok)
                self.assertGreater(total,partial)

    def test_far_progress_is_larger(self):
        from rlpick.envs.forward_reward import closeness, legacy_closeness
        d = torch.tensor([.267, .20, .10, .05, .01, .001])
        gain = closeness(d-.001, d-.001) - closeness(d, d)
        self.assertTrue((gain > 0).all())
        self.assertTrue((gain[:-1] > gain[1:]).all())
        palm = torch.tensor([0., .267])
        pair = torch.tensor([0., .354])
        torch.testing.assert_close(closeness(palm,pair),legacy_closeness(palm,pair))

    def test_sustained_support_only(self):
        costs = [-float(self.step(table=200.)[0]['collision']) for _ in range(60)]
        self.assertEqual(costs[:3], [0.]*3)
        self.assertGreater(costs[3], 0.)
        self.assertAlmostEqual(costs[11], .005)
        self.assertAlmostEqual(costs[-1], .005)
        self.assertEqual(float(self.step(table=0.)[0]['collision']), 0.)
        self.assertAlmostEqual(float(self.step(table=27.5)[0]['collision']), -.0025*8/9)
        self.score.reset(slice(None), self.base, self.zero+.08, self.zero+.06)
        self.assertEqual(float(self.step(table=99.)[0]['collision']), 0.)
        for _ in range(20):
            self.assertEqual(float(self.step(table=4.)[0]['collision']), 0.)

    def test_center_rise_without_contact(self):
        # 方块中心上升但底面仍贴桌时，同样提供高度进度，不能据此判成功。
        cube=self.base.clone()
        cube[:,2]+=.01
        raw,passed,_,_,verified=self.score.step(self.zero+.08,self.zero+.06,cube,self.zero,
                                               torch.zeros(1,4,3),self.zero,torch.zeros(1,15))
        self.assertAlmostEqual(float(weighted(raw)['lift']),.6*GAMMA,places=5)
        self.assertFalse(passed.any())
        self.assertEqual(float(verified),0.)
        r,_,_=self.step()
        self.assertAlmostEqual(float(weighted(raw)['lift']+GAMMA*r['lift']),0.,places=5)

    def test_v26_replay(self):
        self.score=Score(1,'cpu',direct_lift=False)
        self.score.reset(slice(None),self.base,self.zero+.08,self.zero+.06)
        for _ in range(18):
            r,_,_=self.step(height=.1,table=90.)
        self.assertEqual(float(r['lift']),0.)
        self.assertAlmostEqual(float(r['collision']),-.01)

    def test_relative_pad_positions(self):
        from rlpick.envs.policy_io import relative_pad_positions
        cube = torch.tensor([[.2, -.3, .02], [-.3, .1, .03]])
        offsets = torch.arange(-12,12).float().reshape(2,4,3) * .01
        pads = cube[:,None] + offsets
        torch.testing.assert_close(relative_pad_positions(pads,cube),offsets.reshape(2,12)*10)
        torch.testing.assert_close(relative_pad_positions(pads[1:],cube[1:]),offsets[1:].reshape(1,12)*10)

    def test_v28_penalty_scale(self):
        old = Score(1, 'cpu', penalty_scale=.5)
        new = Score(1, 'cpu', penalty_scale=.25)
        for score in (old,new):
            score.reset(slice(None),self.base,self.zero+.08,self.zero+.06)
        for i in range(12):
            args = (self.zero+.03,self.zero+.04,self.base+torch.tensor([[.06,0.,-.07]]),
                    self.zero-.07,torch.zeros(1,4,3),self.zero+80.,torch.ones(1,15)*(-1)**i)
            before,after = [weighted(s.step(*args)[0]) for s in (old,new)]
            for key,value in before.items():
                ratio = .5 if key in ('push','collision','fall','jerk') else 1.
                torch.testing.assert_close(after[key],ratio*value)
        self.assertAlmostEqual(float(after['collision']),-.005/2)
