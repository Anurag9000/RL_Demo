import unittest
from types import SimpleNamespace
import numpy as np
from waffle_pi.human_dynamics import update_human_goals,validate_human_dynamics
from gazebo_sim.vector_env import GazeboVecEnv,PerWorld


class HumanDynamicsTests(unittest.TestCase):
    def setUp(self):
        self.positions=np.array([[-1.,0.],[1.,0.]])
        self.goals=np.array([[-2.,0.],[2.,0.]])
        self.radii=np.array([.3,.3])
        self.robot=np.array([0.,-2.])
        self.robot_goal=np.array([0.,2.])

    def update(self,tick,config,seed=7,positions=None,goals=None):
        return update_human_goals(self.positions if positions is None else positions,
            self.goals if goals is None else goals,self.radii,self.robot,self.robot_goal,
            .25,5.,tick,.25,config,np.random.default_rng(seed))

    def test_waypoint_dwell_creates_a_fixed_departure_window(self):
        world=PerWorld.__new__(PerWorld)
        world.current_human_goals=np.array([[1.,0.]])
        world.routes=np.array([[[1.,0.],[-1.,0.]]])
        world.route=np.zeros(1,dtype=int)
        world.dwell_remaining=np.zeros(1,dtype=int)
        world.waypoint_dwell_ticks=2
        world.human_dynamics=None
        world.human_route_arrival_count=0
        np.testing.assert_array_equal(world.next_human_goals([[1.,0.]]),[[1.,0.]])
        np.testing.assert_array_equal(world.next_human_goals([[.7,0.]]),[[1.,0.]])
        np.testing.assert_array_equal(world.next_human_goals([[.7,0.]]),[[-1.,0.]])
        self.assertEqual(world.human_route_arrival_count,1)

    def test_nonrandomized_scheduled_update_never_samples_random_goals(self):
        cfg=dict(regime='nonrandomized',random_goal_changing=False,
                 route_policy='cyclic_waypoints')
        goals,changed,failed=self.update(20,cfg)
        self.assertEqual(changed,0)
        self.assertEqual(failed,0)
        arrived=self.positions.copy(); arrived[0]=self.goals[0]
        goals,changed,failed=self.update(21,cfg,positions=arrived)
        self.assertEqual(changed,0)
        self.assertEqual(failed,0)
        np.testing.assert_array_equal(goals,self.goals)

    def test_per_world_nonrandomized_arrival_cycles_fixed_waypoints(self):
        world=object.__new__(PerWorld)
        world.human_dynamics=dict(regime='nonrandomized',route_policy='cyclic_waypoints',
            random_goal_changing=False,random_goal_change_interval_s=0.,
            random_goal_change_chance=0.)
        world.routes=np.array([[[-2.,0.],[2.,0.]],[[-3.,0.],[3.,0.]]])
        world.route=np.zeros(2,dtype=np.int64)
        world.current_human_goals=world.routes[:,0].copy()
        world.radius=self.radii.copy(); world.goal=self.robot_goal.copy()
        world.state={'truth':np.array([self.robot[0],self.robot[1],0.])}
        world.cfg=SimpleNamespace(robot=SimpleNamespace(radius=.25),
                                  env=SimpleNamespace(time_step=.25))
        world.profile={'scene':{'arena_half_extent_m':5.,'rectangles_m':[]}}
        world.n=2; world.policy_tick=0; world.rng=np.random.default_rng(7)
        world.human_goal_change_count=0; world.human_goal_sample_failures=0
        world.human_route_arrival_count=0
        first=world.next_human_goals(self.positions.copy())
        np.testing.assert_array_equal(first,world.routes[:,0])
        second=world.next_human_goals(first.copy())
        np.testing.assert_array_equal(second,world.routes[:,1])
        returned=world.next_human_goals(second.copy())
        np.testing.assert_array_equal(returned,world.routes[:,0])
        self.assertEqual(world.human_goal_change_count,0)
        self.assertEqual(world.human_route_arrival_count,4)

    def test_randomized_mid_episode_changes_follow_interval_and_are_seeded(self):
        cfg=dict(regime='randomized',random_goal_changing=True,
                 random_goal_change_interval_s=1.,random_goal_change_chance=1.,
                 route_policy='cyclic_waypoints')
        early,changed,_=self.update(2,cfg,positions=self.goals.copy())
        self.assertEqual(changed,0)
        first=self.update(3,cfg,seed=11)
        second=self.update(3,cfg,seed=11)
        self.assertEqual(first[1],2)
        np.testing.assert_array_equal(first[0],second[0])
        self.assertFalse(np.array_equal(first[0],self.goals))

    def test_goal_sampling_respects_arena_and_robot_clearance(self):
        cfg=dict(regime='randomized',random_goal_changing=True,
                 random_goal_change_interval_s=.25,random_goal_change_chance=1.,
                 route_policy='cyclic_waypoints',goal_clearance_m=.2)
        positions=self.positions.copy(); positions[0]=self.goals[0]
        goals,changed,failed=self.update(1,cfg,positions=positions)
        self.assertEqual(changed,2)
        self.assertEqual(failed,0)
        self.assertLessEqual(np.abs(goals[0]).max(),5.-.3-.2)
        self.assertGreaterEqual(np.linalg.norm(goals[0]-self.robot),.3+.2+.25)
        self.assertGreaterEqual(np.linalg.norm(goals[0]-positions[1]),.3+.2+.3)

    def test_invalid_interval_is_rejected(self):
        cfg=dict(regime='randomized',random_goal_changing=True,
                 random_goal_change_interval_s=.3,random_goal_change_chance=.5)
        with self.assertRaisesRegex(ValueError,'whole number'):
            self.update(4,cfg)

    def test_five_second_change_occurs_on_twentieth_policy_boundary(self):
        cfg=dict(regime='randomized',random_goal_changing=True,
                 random_goal_change_interval_s=5.,random_goal_change_chance=1.,
                 route_policy='cyclic_waypoints')
        before=self.update(18,cfg)
        at_boundary=self.update(19,cfg)
        self.assertEqual(before[1],0)
        self.assertEqual(at_boundary[1],2)

    def test_per_world_applies_goal_change_at_five_second_boundary(self):
        world=object.__new__(PerWorld)
        world.human_dynamics=dict(regime='randomized',random_goal_changing=True,
            random_goal_change_interval_s=5.,random_goal_change_chance=1.,
            route_policy='cyclic_waypoints')
        world.routes=np.stack([self.goals,self.goals])
        world.route=np.zeros(2,dtype=np.int64)
        world.current_human_goals=self.goals.copy()
        world.radius=self.radii.copy()
        world.goal=self.robot_goal.copy()
        world.state={'truth':np.array([self.robot[0],self.robot[1],0.])}
        world.cfg=SimpleNamespace(robot=SimpleNamespace(radius=.25),
                                  env=SimpleNamespace(time_step=.25))
        world.profile={'scene':{'arena_half_extent_m':5.,'rectangles_m':[]}}
        world.n=2
        world.policy_tick=19
        world.rng=np.random.default_rng(7)
        world.human_route_arrival_count=0
        world.human_goal_change_count=0
        world.human_goal_sample_failures=0
        result=world.next_human_goals(self.positions)
        self.assertEqual(world.policy_tick,20)
        self.assertEqual(world.human_goal_change_count,2)
        self.assertEqual(world.human_goal_sample_failures,0)
        self.assertFalse(np.array_equal(result,self.goals))
        retained=world.next_human_goals(self.positions)
        np.testing.assert_array_equal(retained,result)
        self.assertEqual(world.human_goal_change_count,2)
        # Only the pedestrian who arrives resumes its configured route.
        positions=self.positions.copy()
        positions[0]=retained[0]
        resumed=world.next_human_goals(positions)
        np.testing.assert_array_equal(resumed[0],world.routes[0,1])
        np.testing.assert_array_equal(resumed[1],retained[1])

    def test_invalid_nonfinite_timing_is_rejected(self):
        cfg=dict(regime='randomized',random_goal_changing=True,
                 random_goal_change_interval_s=5.,random_goal_change_chance=.5)
        with self.assertRaisesRegex(ValueError,'robot, arena or timestep'):
            update_human_goals(self.positions,self.goals,self.radii,self.robot,
                self.robot_goal,.25,float('nan'),0,.25,cfg,np.random.default_rng(1))

    def test_regime_schema_validation(self):
        with self.assertRaisesRegex(ValueError,'randomized or nonrandomized'):
            validate_human_dynamics(dict(regime='mixed'))

    def test_arrival_goal_change_contract_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'arrival goal changes are unsupported'):
            validate_human_dynamics(dict(regime='nonrandomized',
                random_goal_changing=False,end_goal_changing=True))


    def test_performance_report_aggregates_run_counters(self):
        env=object.__new__(GazeboVecEnv)
        timing=dict(reset_s=0.,physics_ipc_s=0.,detector_s=0.,step_s=0.,steps=0,resets=0)
        env.worlds=[SimpleNamespace(index=0,timing=timing,
            human_dynamics={'regime':'randomized'},human_goal_change_count=3,
            human_goal_sample_failures=1,human_route_arrival_count=8,episode=4),
            SimpleNamespace(index=1,timing=timing,
            human_dynamics={'regime':'randomized'},human_goal_change_count=2,
            human_goal_sample_failures=0,human_route_arrival_count=6,episode=3)]
        env.detector_pool=None
        report=env.performance_report()['human_dynamics']
        self.assertEqual(report['goal_changes'],5)
        self.assertEqual(report['sample_failures'],1)
        self.assertEqual(report['route_arrivals'],14)
        self.assertEqual(report['episodes_started'],7)
        self.assertEqual(report['per_world'][0]['route_arrivals'],8)


if __name__=='__main__':
    unittest.main()
