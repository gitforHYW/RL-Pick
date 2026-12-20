"""在项目根目录执行 PYTHONPATH=src python -m unittest discover -s tests。"""

import unittest

import torch

from rlpick.envs.curriculum import (
    Curriculum, clearance_record, grasp_progress, incremental_grip, lost_event, opposing_contact,
    pad_errors, pad_pair, reach_reward, record_progress, release_event, stage_rewards, table_contact,
)


class CurriculumTests(unittest.TestCase):
    def test_dense_reach(self):
        # 掌心在 14 cm 内，构造综合距离分别为 0、10、20、10 cm 的四个环境。
        xyz = torch.zeros(4, 3)
        reward = reach_reward(xyz, xyz, torch.tensor([0., .1, .2, .1]) / .65)
        torch.testing.assert_close(reward, torch.tensor([.01, .003678794, .001353353, .003678794]))
        self.assertGreater(reward[1] * 2, reward[1] + reward[2])

    def test_palm_standoff(self):
        palm = torch.tensor([[.3, 0., 0.], [.14, 0., 0.], [.08, 0., 0.], [.08, 0., 0.]])
        score = reach_reward(palm, torch.zeros_like(palm), torch.tensor([.1, .1, .1, .04]))
        self.assertTrue(score[0] < score[1] == score[2] < score[3])

    def test_zero_holds_and_limits_clamp(self):
        target = torch.tensor([0., .7, 1., .5])
        command = incremental_grip(target, torch.tensor([-1., 0., 1., -1.]))
        torch.testing.assert_close(command, torch.tensor([0., .7, 1., .42]))

    def test_record_per_finger_and_env(self):
        # 第一个环境只有食指靠近，第二个环境只有拇指靠近。退后再靠近没有重复奖励。
        start = torch.tensor([[.2, .2], [.1, .1]])
        now = torch.tensor([[.15, .3], [.2, .08]])
        gain, best = record_progress(now, start)
        torch.testing.assert_close(gain, torch.tensor([[.05, 0.], [0., .02]]))
        for distances in (start, now):
            again, best = record_progress(distances, best)
            self.assertFalse(again.any())

    def test_clearance_requires_contact_and_time(self):
        contacts = torch.tensor([15, 0, 15, 15, 14])
        air, passed = grasp_progress(contacts, torch.tensor([0, 2, 1, 2, 5]),
                                     torch.tensor([0., .05, .02, .01, .01]))
        self.assertEqual(air.tolist(), [0, 0, 2, 3, 6])
        self.assertEqual(passed.tolist(), [False, False, False, True, False])

    def test_table_force_dead_zone_gate_and_cap(self):
        force = torch.tensor([0., 2., 4., 5., 26., 50., 184.])
        penalty, blocked, steps = table_contact(force, torch.full_like(force, 14, dtype=torch.long))
        torch.testing.assert_close(penalty, torch.tensor([0., 0., -.000125, -.001875, -.015, -.03, -.03]))
        self.assertEqual(blocked.tolist(), [False, False, False, True, True, True, True])

    def test_table_ramp_and_reset(self):
        previous = torch.tensor([0, 4, 5, 9, 14, 19, 14])
        force = torch.tensor([50., 50., 50., 50., 50., 50., 0.])
        penalty, blocked, steps = table_contact(force, previous)
        torch.testing.assert_close(penalty, torch.tensor([-.003, -.003, -.0057, -.0165, -.03, -.03, 0.]))
        self.assertEqual(steps.tolist(), [1, 5, 6, 10, 15, 20, 0])
        self.assertFalse(blocked[-1])
        self.assertAlmostEqual(table_contact(force.fill_(50.), steps)[0][-1].item(), -.003)

    def test_pad_errors_sign_and_order(self):
        cube = torch.tensor([[1., 2., 3.], [0., 0., 0.]])
        tips = torch.tensor([[[0., 3., 1.], [2., 0., 4.]], [[1., 2., 3.], [0., 0., 0.]]])
        torch.testing.assert_close(pad_errors(tips, cube), torch.tensor([
            [1., -1., 2., -1., 2., -1.], [-1., -2., -3., 0., 0., 0.],
        ]))

    def test_any_opposing_finger(self):
        # 传感器顺序固定。前四行分别是食指、中指、无名指、多指。后四行只有拇指、
        # 只有普通指、相邻面接触、力不足，都不算夹持。
        forces = torch.zeros(8, 4, 3)
        forces[:, 1, 0] = 1.
        forces[0, 0, 0] = forces[1, 2, 0] = forces[2, 3, 0] = -1.
        forces[3, 2:, 0] = -1.
        forces[5, 1, 0] = 0.
        forces[5, 0, 0] = -1.
        forces[6, 2, 1] = 1.
        forces[7, 3, 0] = -.04
        self.assertEqual(opposing_contact(forces.norm(dim=2), forces).tolist(), [True]*4 + [False]*4)
        pads = torch.zeros(1, 4, 3)
        pads[0, :, 0] = torch.tensor([.15, -.05, .03, .10])
        mean, far = pad_pair(pads, torch.zeros(1, 3))
        torch.testing.assert_close(mean, torch.tensor([.04]))
        torch.testing.assert_close(far, torch.tensor([.05]))

    def test_early_release_only_once(self):
        armed = torch.tensor([False])
        events = []
        for held, lost in [(4,0),(0,3),(5,0),(0,1),(0,2),(1,0),(0,3),(0,4),(5,0),(0,3)]:
            event, armed = lost_event(armed, torch.tensor([held]), torch.tensor([lost]))
            events.append(event.item())
        self.assertEqual(events, [False]*6 + [True, False, False, True])

    def test_height_requires_real_progress(self):
        history, best = torch.zeros(1, 2), torch.zeros(1)
        # 单帧弹跳、脱手飞行和 0.2 mm 的噪声均不应刷新纪录。
        for h, active in [(.02, True), (.1, False)] + [(.0002, True)]*3:
            gain, history = clearance_record(torch.tensor([h]), torch.tensor([active]), history, best)
            self.assertEqual(gain.item(), 0.)
        for h in [.001]*4 + [0.]*3 + [.001]*3 + [.03]*3:
            gain, history = clearance_record(torch.tensor([h]), torch.tensor([True]), history, best)
            best += gain
        self.assertAlmostEqual(best.item(), .01)

    def test_release_gate(self):
        offsets = torch.zeros(8, 3)
        offsets[:, 2] = torch.tensor([.116, .116, .116, .116, .116, .10, .18, .116])
        offsets[7, 0] = .09
        idx = torch.arange(8)
        event = release_event(idx != 1, idx == 2, (idx == 3).long()*4, idx == 4,
                              offsets, torch.full_like(offsets, .024), torch.tensor([.1045,.132]), .078)
        self.assertEqual(event.tolist(), [True] + [False]*7)

    def test_progress_and_exploits(self):
        # 分别检查轻捏、松手、抓取过关、抬升过关、搬运、正确释放、稳定放置和失败。
        phase = torch.tensor([0, 0, 0, 1, 2, 2, 2, 1])
        idx = torch.arange(8)
        terms = stage_rewards(
            phase=phase, reach_reward=2.*(idx == 0), hold_gain=10*(idx == 0),
            clearance_gain=.01*(idx == 2), lift_gain=.09*(idx == 3),
            lost=idx == 1, contact=idx <= 4, carry_gain=torch.full((8,), .1),
            caught=idx == 2, raised=idx == 3, released=idx == 5, placed=idx == 6,
            failed=idx == 7, arm_dq=torch.zeros(8, 6), finger_dq=torch.zeros(8, 16),
        )
        torch.testing.assert_close(sum(terms.values()),
                                   torch.tensor([2.5, -.5, 10., 14.5, 3., 3., 20., -5.]))

    def test_promotion_requires_new_window(self):
        course = Curriculum()
        self.assertFalse(course.update(100, 59))
        self.assertFalse(course.update(99, 60))
        self.assertTrue(course.update(1, 0))
        self.assertEqual(course.level, 1)
        self.assertFalse(course.update(0, 0))
        self.assertTrue(course.update(100, 60))
        self.assertEqual(course.level, 2)
        self.assertFalse(course.update(100, 100))

    def test_replay_and_later_courses_only_use_home(self):
        rows = torch.arange(512)
        course = Curriculum(False)
        course.level = 0
        self.assertFalse(course.sample(rows).any())
        course = Curriculum()
        self.assertTrue((course.sample(rows) <= 1).all())
        for level in (1, 2):
            course.level = level
            self.assertFalse(course.sample(rows).any())
