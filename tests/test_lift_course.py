"""抓取抬升的计时与晋级测试。无需启动 Isaac Sim。"""
import unittest

import torch

from rlpick.envs.lift_course import LiftCourse, lift_counts


class LiftTests(unittest.TestCase):
    def test_grip_and_lift(self):
        # 四个副本依次模拟正常抬升、只夹不抬、弹飞和最后一步松手。
        held = air = torch.zeros(4, dtype=torch.long)
        for step in range(15):
            contact = torch.tensor([True, True, False, step < 14])
            height = torch.tensor([.1 if step >= 9 else 0., .099, .2, .11])
            held, air, passed = lift_counts(contact, height, held, air)
            if step < 14:
                self.assertFalse(passed.any())
        self.assertEqual(passed.tolist(), [True, False, False, False])
        self.assertEqual(air.tolist(), [6, 0, 0, 0])

    def test_start_distance(self):
        course = LiftCourse()
        for index in (3, 2, 1):
            self.assertEqual(course.sample(torch.arange(2)).tolist(), [index, index])
            self.assertFalse(course.update(128, 76))
            self.assertFalse(course.update(100, 70))
            self.assertTrue(course.update(28, 7))
        self.assertFalse(course.update(512, 512))
        self.assertEqual(course.NAMES[course.level], "home")


class FineLiftTests(unittest.TestCase):
    def test_training_review_and_evaluation(self):
        from rlpick.envs.lift_course import FineLiftCourse
        course = FineLiftCourse()
        torch.manual_seed(42)
        starts = course.sample(torch.arange(10000))
        self.assertEqual(set(starts.tolist()), {7, 8})
        self.assertAlmostEqual((starts == 8).float().mean().item(), .30, delta=.02)
        course.evaluating = True
        self.assertEqual(course.sample(torch.arange(4)).tolist(), [8, 7, 8, 7])
        self.assertFalse(course.advance(.79, 1.))
        self.assertFalse(course.advance(1., .59))
        for name in ("5mm", "10mm", "15mm", "20mm", "short", "mid", "home"):
            self.assertTrue(course.advance(.8, .6))
            self.assertEqual(course.NAMES[course.level], name)
        self.assertFalse(course.advance(1., 1.))
        replay = FineLiftCourse(enabled=False)
        self.assertEqual(replay.sample(torch.arange(3)).tolist(), [7, 7, 7])

    def test_signed_progress(self):
        from rlpick.envs.lift_course import approach_progress
        before = torch.tensor([.015, .005, .005, .015])
        after = torch.tensor([.005, .015, .04, .005])
        grasp = torch.tensor([False, False, True, False])
        table = torch.tensor([False, False, False, True])
        result = approach_progress(before, after, grasp, table)
        torch.testing.assert_close(result, torch.tensor([.2, -.2, 0., 0.]))
