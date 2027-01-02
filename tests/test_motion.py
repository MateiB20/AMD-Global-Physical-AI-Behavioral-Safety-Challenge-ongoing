import unittest
import numpy as np
from src.features.motion_features import acceleration_features, project_risks


class AccelerationTests(unittest.TestCase):
    def test_constant_speed(self):
        t = np.linspace(-.8, 0, 9)
        xyz = np.column_stack((2*t + 1, t**2, 4*t))
        np.testing.assert_allclose(acceleration_features(t, xyz, xyz), 0, atol=1e-6)

    def test_known_acceleration_irregular_sampling(self):
        t = np.array([-.8, -.6, -.25, -.1, 0])
        robot = np.column_stack((1.5*t**2 - t, t, -2*t**2))
        human = np.column_stack((t, t, t**2))
        np.testing.assert_allclose(acceleration_features(t, robot, human),
                                   [3, -4, 5, 0, 2, 2], atol=1e-6)

    def test_reject_invalid_times(self):
        for t in ([-1, 0], [-1, 0, 0], [-1, 0, .1], [-1, np.nan, 0]):
            with self.assertRaises(ValueError):
                acceleration_features(t, np.zeros((len(t), 3)), np.zeros((len(t), 3)))


class ProjectionTests(unittest.TestCase):
    def test_independent_actions_and_no_mutation(self):
        p = np.array([[.4, .2, .8, .9, .6, .3, .01, .02, .03]])
        before = p.copy()
        q = project_risks(p)
        np.testing.assert_allclose(q, [[.3, .3, .8, .6, .6, .6, .01, .02, .03]])
        np.testing.assert_array_equal(p, before)
        np.testing.assert_array_equal(project_risks(q), q)

    def test_bounds_and_squared_error(self):
        rng = np.random.default_rng(41)
        p = rng.uniform(-.1, 1.1, (100, 9))
        y = np.sort(rng.random((100, 3, 3)), axis=2).reshape(-1, 9)
        q = project_risks(p)
        self.assertTrue(((q >= 0) & (q <= 1)).all())
        self.assertTrue((np.diff(q.reshape(-1, 3), axis=1) >= 0).all())
        self.assertTrue((((q-y)**2).sum(axis=1) <= ((p-y)**2).sum(axis=1) + 1e-12).all())

    def test_invalid_predictions(self):
        for p in (np.zeros((2, 8)), np.full((1, 9), np.nan)):
            with self.assertRaises(ValueError):
                project_risks(p)
