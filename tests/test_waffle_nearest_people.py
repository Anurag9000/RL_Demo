import unittest
import numpy as np
from waffle_pi.tracking import Tracker, nearest_people

class NearestPeopleTests(unittest.TestCase):
    def test_over_capacity_retains_closest_and_remains_trackable(self):
        points=np.array([[4.,0.], [1.,0.], [.2,0.], [0.,-.2], [2.,0.]])
        selected=nearest_people(points,[0.,0.],3)
        np.testing.assert_allclose(selected, [[.2,0.], [0.,-.2], [1.,0.]])
        tracker=Tracker(3)
        tracker.update(selected,1.)
        self.assertFalse(tracker.overflow)
        self.assertEqual(tracker.seen.sum(),3)
    def test_new_nearer_person_replaces_unmatched_track(self):
        tracker=Tracker(3)
        tracker.update([[.2,0.],[1.,0.],[2.,0.]],1.)
        selected=nearest_people([[.2,0.],[1.,0.],[2.,0.],[-.2,0.]],[0.,0.],3)
        reused=tracker.update(selected,1.25,replace_unmatched=True)
        self.assertFalse(tracker.overflow)
        self.assertEqual(tracker.seen.sum(),3)
        self.assertEqual(reused.sum(),1)
        self.assertTrue(np.any(np.linalg.norm(tracker.pos-[-.2,0.],axis=1)<1e-6))

    def test_gazebo_observation_keeps_nearest_when_detector_overflows(self):
        from types import SimpleNamespace
        from gazebo_sim.vector_env import PerWorld
        from waffle_pi.tracking import TrajectoryHistory
        world=PerWorld.__new__(PerWorld)
        world.n=2;world.args=SimpleNamespace(waffle_paper_policy_only=True)
        world.cfg=SimpleNamespace(robot=SimpleNamespace(sensor_range=5.,radius=.25,v_pref=.1))
        world.state={'odom':[0.,0.,0.],'time':1.,'twist':[0.,0.]}
        world.goal=np.array([3.,0.]);world.points=np.array([[3.,0.],[.3,0.],[1.,0.]])
        world.last_stamp=1.;world.used_stamp=0.;world.fault=False;world.obstacle_policy=False
        world.tracker=Tracker(2);world.history=TrajectoryHistory(2,5);world.detection_overflows=0;world.observation_faults=0;world.observation_reuses=0
        obs=world.observe()
        self.assertFalse(world.fault)
        self.assertEqual(world.detection_overflows,1)
        self.assertEqual(obs['visible_masks'].sum(),2)
        np.testing.assert_allclose(obs['spatial_edges'][:,:2],[[.3,0.],[1.,0.]],atol=1e-6)
        world.state['time']=1.25;world.last_stamp=1.25
        world.points=np.array([[.3,0.],[0.,-.4],[3.,0.]])
        obs=world.observe()
        self.assertFalse(world.fault)
        self.assertEqual(obs['visible_masks'].sum(),2)
        self.assertTrue(np.any(np.isclose(obs['spatial_edges'][:,1],-.4)))
        self.assertEqual(world.detection_overflows,2)
        frames=len(world.history.frames)
        world.state['time']=1.35
        obs=world.observe()
        self.assertFalse(world.fault)
        self.assertEqual(world.observation_reuses,1)
        self.assertEqual(len(world.history.frames),frames)
        world.state['time']=1.8
        obs=world.observe()
        self.assertTrue(world.fault)
        self.assertEqual(world.observation_faults,1)
        self.assertFalse(obs['visible_masks'].any())
        world.points=None;world.last_stamp=1.9;world.state['time']=1.9
        world.observe()
        self.assertEqual(world.observation_faults,2)

    def test_empty_and_invalid_inputs(self):
        self.assertEqual(nearest_people([], [0.,0.],3).shape,(0,2))
        with self.assertRaises(ValueError): nearest_people([[float('nan'),0.]], [0.,0.],3)
        with self.assertRaises(ValueError): nearest_people([], [0.,0.],0)

if __name__ == '__main__': unittest.main()
