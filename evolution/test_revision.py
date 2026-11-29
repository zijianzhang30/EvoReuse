from types import SimpleNamespace
import math
import unittest

from EvoReuse.evolution.revise_relative_tcp import REVISED_EXECUTE
from EvoReuse.runtime.skill_cell import validate_source


class MotionFixture:
    def __init__(self, residuals, status='completed'):
        self.position = (0.1,0.2,0.3)
        self.orientation = (1.0,0.0,0.0,0.0)
        self.requests = []
        self.residuals = iter(residuals)
        self.status = status

    def state(self):
        return SimpleNamespace(tcp={'right':self.position},terminated=False,truncated=False,
                               arm=lambda _:SimpleNamespace(tcp_pos=self.position,tcp_quat_wxyz=self.orientation))

    def move_to(self, xyz, arm, quat_wxyz):
        self.requests.append((xyz,arm,quat_wxyz))
        residual = next(self.residuals)
        self.position = (xyz[0],xyz[1],xyz[2]-residual)
        return SimpleNamespace(status=self.status,reached=True,blocked=False,truncated=False,
                               terminated=False,dist_to_target_m=residual,orientation_error_deg=0.0)


class RevisionTest(unittest.TestCase):
    arguments = dict(arm='right',dx_m=0.0,dy_m=0.0,dz_m=0.010,position_tol_m=0.002,orientation_tol_deg=1)

    def run_revision(self, robot):
        ns = {'math':math}
        # Unit-test fixture for the deterministic template. Runtime uses the official toolkit.
        exec(validate_source('execute',REVISED_EXECUTE),ns)
        return ns['execute'](robot,self.arguments)

    def test_missed_target_gets_one_repeat_with_identical_pose(self):
        robot=MotionFixture([0.002254,0.0005])
        result=self.run_revision(robot)
        self.assertEqual(len(robot.requests),2)
        self.assertEqual(robot.requests[0],robot.requests[1])
        self.assertLess(result['dist_to_target_m'],self.arguments['position_tol_m'])

    def test_success_and_native_rejection_do_not_repeat(self):
        for residual,status in ((0.0006,'completed'),(0.002254,'rejected')):
            with self.subTest(status=status):
                robot=MotionFixture([residual],status=status)
                self.run_revision(robot)
                self.assertEqual(len(robot.requests),1)
