import unittest
import tempfile
from pathlib import Path
import numpy as np
from waffle_pi.paper_metrics import intrusion_metrics, aggregate_intrusion_metrics, aggregate_success_navigation_metrics, paper_outcome_percentages
from waffle_pi.offline_metrics import score_trace_file, score_trace_directory, verify_and_apply_offline_metrics, verify_trace_contract


class PaperMetrics(unittest.TestCase):
    def test_policy_action_trace_checks_mapping_and_post_collision_stop(self):
        from waffle_pi.offline_metrics import score_policy_actions
        z=np.asarray([[.2,-.3]])
        v,w=(np.tanh(z)*[.1,.5])[0]
        data=dict(policy_latents=z,command_samples=np.asarray([[.25,v,w,v,w,.01,.02,0.],
            [.35,v,w,0.,0.,0.,0.,1.]]),command_reasons=np.asarray(['policy_only','collision']),
            command_columns=np.asarray(['time','requested_v','requested_w','sent_v','sent_w',
                                        'measured_v','measured_w','blocked']),
            substeps_per_policy_step=np.asarray(2),action_limits=np.asarray([.1,.5]),
            first_failure_valid=np.asarray(True),first_failure_time=np.asarray(.3))
        result=score_policy_actions(data,1,'signed_tanh_v1')
        self.assertEqual(result['policy_substeps'],1)
        self.assertEqual(result['post_collision_stop_substeps'],1)
        quantized=dict(data,command_samples=data['command_samples'].copy())
        quantized['command_samples'][0,3:5]=np.trunc(quantized['command_samples'][0,1:3]*100.)/100.
        self.assertTrue(score_policy_actions(quantized,1,'signed_tanh_v1','robotis_ros2_centistep_v1')['verified'])
        with self.assertRaisesRegex(ValueError,'changed before collision'):
            score_policy_actions(quantized,1,'signed_tanh_v1','raw_v1')
        bad=dict(data,command_samples=data['command_samples'].copy())
        bad['command_samples'][0,3]=0.
        with self.assertRaisesRegex(ValueError,'changed before collision'):
            score_policy_actions(bad,1,'signed_tanh_v1')
        bad=dict(data,first_failure_time=np.asarray(.4))
        with self.assertRaisesRegex(ValueError,'post-collision stop'):
            score_policy_actions(bad,1,'signed_tanh_v1')

    def test_policy_observation_age_and_alignment(self):
        from waffle_pi.offline_metrics import score_policy_observations
        data=dict(observation_samples=np.asarray([[1.,.9,1.,0.,0.,1.],[1.25,.9,1.,0.,1.,1.]]),
            observation_columns=np.asarray(['decision_time','detection_time','stamp_valid','fault','reused','visible_count']),
            observed_positions=np.zeros((2,1,2)),observed_visible=np.ones((2,1),dtype=bool),
            gst_forecasts=np.zeros((2,1,5,2)),gst_forecast_valid=np.ones((2,1),dtype=bool),
            cv_forecasts=np.zeros((2,1,5,2)),cv_forecast_valid=np.ones((2,1),dtype=bool))
        times=np.asarray([1.,1.25,1.5]);humans=np.zeros((6,1,2))
        result=score_policy_observations(data,times,humans)
        self.assertEqual(result['reused_frames'],1)
        self.assertAlmostEqual(result['mean_age_s'],.225)
        self.assertAlmostEqual(result['max_age_s'],.35)
        bad=dict(data,observation_samples=data['observation_samples'].copy())
        bad['observation_samples'][1,0]=1.3
        with self.assertRaisesRegex(ValueError,'invalid policy observation trace'):
            score_policy_observations(bad,times,humans)

    def test_decision_observation_counts_must_match_trace(self):
        from waffle_pi.offline_metrics import verify_policy_observation_counts
        episode={'scenario_id':'case','observation_fault_frames':1,'observation_reuse_frames':2}
        trace={'scenario_id':'case','policy_observation_trace':{'verified':True,'fault_frames':1,'reused_frames':2}}
        verify_policy_observation_counts([episode],{'episodes':[trace]})
        for key in ('observation_fault_frames','observation_reuse_frames'):
            with self.assertRaisesRegex(RuntimeError,'Observation count disagrees'):
                verify_policy_observation_counts([{**episode,key:99}],{'episodes':[trace]})
        with self.assertRaisesRegex(RuntimeError,'scenario IDs'):
            verify_policy_observation_counts([{**episode,'scenario_id':'different'}],{'episodes':[trace]})

    def test_json_publish_does_not_overwrite_or_expose_partial_output(self):
        from waffle_pi.offline_metrics import publish_json
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'result.json'
            with self.assertRaises(ValueError):
                publish_json(path,{'invalid':float('nan')})
            self.assertEqual(list(Path(root).iterdir()),[])
            publish_json(path,{'valid':1})
            first=path.read_bytes()
            with self.assertRaises(FileExistsError):
                publish_json(path,{'valid':2})
            self.assertEqual(path.read_bytes(),first)
            self.assertEqual(list(Path(root).iterdir()),[path])

    def test_itr_uses_future_truth_sd_uses_current_time(self):
        robot = np.array([[0., 0.], [0., 0.], [0., 0.]])
        # At t=0 future truth intrudes, but current closest center distance is 3m.
        # At t=1 no future truth intrudes. Initial truth is deliberately distinct.
        humans = np.array([[[3., 0.]], [[.5, 0.]], [[3., 0.]], [[3., 0.]], [[3., 0.]], [[3., 0.]], [[3., 0.]]])
        result = intrusion_metrics(robot, humans, [.3], .25, future_steps=5)
        self.assertEqual(result['paper_intrusion_steps'], 1)
        self.assertEqual(result['paper_episode_steps'], 2)
        self.assertEqual(result['paper_itr'], .5)
        self.assertAlmostEqual(result['paper_sd_m'], 3.)
        self.assertAlmostEqual(result['paper_sd_sum_m'], 3.)
        self.assertEqual(result['paper_sd_count'], 1)

    def test_current_closest_human_is_selected(self):
        robot = np.zeros((2, 2))
        humans = np.full((6, 2, 2), 4.)
        humans[0] = [[1., 0.], [.2, 0.]]
        # Exactly radius sum at future t=1 is not intrusion; second human overlaps.
        humans[1] = [[.55, 0.], [.1, 0.]]
        result = intrusion_metrics(robot, humans, [.3, .3], .25, 5)
        self.assertEqual(result['paper_intrusion_steps'], 1)
        self.assertAlmostEqual(result['paper_sd_m'], .2)

    def test_contact_boundary_is_not_an_intrusion(self):
        robot = np.zeros((2, 2))
        humans = np.full((7, 1, 2), [.55, 0.])
        result = intrusion_metrics(robot, humans, [.3], .25, 5)
        self.assertEqual(result['paper_intrusion_steps'], 0)
        self.assertEqual(result['paper_itr'], 0.)
        self.assertIsNone(result['paper_sd_m'])

    def test_requires_complete_ground_truth_horizon(self):
        with self.assertRaises(ValueError):
            intrusion_metrics(np.zeros((2, 2)), np.zeros((5, 1, 2)), [.3], .25, 5)

    def test_no_intrusions_has_undefined_sd(self):
        result = intrusion_metrics(np.zeros((2, 2)), np.full((7, 1, 2), 4.), [.3], .25, 5)
        self.assertEqual(result['paper_itr'], 0.)
        self.assertIsNone(result['paper_sd_m'])
        self.assertEqual(result['paper_sd_count'], 0)

    def test_offline_trace_scorer_recomputes_and_aggregates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            robot=np.zeros((2,2),dtype=np.float32)
            base=dict(robot_positions=robot,human_radii=np.asarray([.3]),human_ids=np.asarray(['person_0']),
                robot_times=np.asarray([2.,2.25]),human_times=np.arange(6,dtype=np.float64)*.25+2.,
                robot_radius=np.asarray(.25),future_steps=np.asarray(5),episode_steps=np.asarray(1),policy_dt=np.asarray(.25),
                scenario_index=np.asarray(0),scenario_id=np.asarray('case'),split=np.asarray('validation'),
                seed=np.asarray(7),lane=np.asarray(0),episode_number=np.asarray(1),profile_sha256=np.asarray('profile'),
                checkpoint_sha256=np.asarray('checkpoint'),detector_sha256=np.asarray('detector'),
                model_sdf_sha256=np.asarray('model'),worker_sha256=np.asarray('worker'),
                online_sd_m=np.asarray(0.),online_sd_valid=np.asarray(False))
            humans_clear=np.full((6,1,2),4.,dtype=np.float32)
            np.savez_compressed(root/'clear.npz',human_positions=humans_clear,online_itr=np.asarray(0.),**base)
            humans_intrude=humans_clear.copy(); humans_intrude[0,0]=[1.,0.]; humans_intrude[1,0]=[.1,0.]
            base_intrude=dict(base,online_itr=np.asarray(1.),online_sd_m=np.asarray(1.),
                              online_sd_valid=np.asarray(True),scenario_id=np.asarray('intrusion'))
            base_intrude['human_positions']=humans_intrude
            np.savez_compressed(root/'intrusion.npz',**base_intrude)
            result=score_trace_directory(root)
            self.assertEqual(result['trace_count'],2)
            self.assertAlmostEqual(result['mean_episode_itr'],.5)
            self.assertEqual(result['intrusion_steps'],1)
            self.assertAlmostEqual(result['pooled_sd_m'],1.)
            self.assertTrue(result['all_online_parity'])
            self.assertEqual(result['episodes'][0]['checkpoint_sha256'],'checkpoint')
            self.assertEqual(result['episodes'][0]['human_ids'],['person_0'])
            self.assertEqual(result['episodes'][0]['human_time_end'],3.25)
            verify_trace_contract(result,None,None)
            with self.assertRaisesRegex(RuntimeError,'policy-only mode'):
                verify_trace_contract(result,True,None)
            base_intrude['waffle_paper_policy_only']=np.asarray(True)
            base_intrude['waffle_tracking_contract']=np.asarray('nearest_v1')
            np.savez_compressed(root/'intrusion.npz',**base_intrude)
            with self.assertRaisesRegex(ValueError,'mixed trace provenance for waffle_paper_policy_only'):
                score_trace_directory(root)
            base['waffle_paper_policy_only']=np.asarray(True)
            base['waffle_tracking_contract']=np.asarray('nearest_v1')
            np.savez_compressed(root/'clear.npz',human_positions=humans_clear,online_itr=np.asarray(0.),**base)
            base_intrude['waffle_tracking_contract']=np.asarray('other_v1')
            np.savez_compressed(root/'intrusion.npz',**base_intrude)
            with self.assertRaisesRegex(ValueError,'mixed trace provenance for waffle_tracking_contract'):
                score_trace_directory(root)
            base_intrude['waffle_tracking_contract']=np.asarray('nearest_v1')
            np.savez_compressed(root/'intrusion.npz',**base_intrude)
            verify_trace_contract(score_trace_directory(root),True,'nearest_v1')
            base_intrude['waffle_action_contract']=np.asarray('signed_tanh_v1')
            np.savez_compressed(root/'intrusion.npz',**base_intrude)
            with self.assertRaisesRegex(ValueError,'mixed trace provenance for waffle_action_contract'):
                score_trace_directory(root)
            base['waffle_action_contract']=np.asarray('signed_tanh_v1')
            np.savez_compressed(root/'clear.npz',human_positions=humans_clear,online_itr=np.asarray(0.),**base)
            verify_trace_contract(score_trace_directory(root),True,'nearest_v1','signed_tanh_v1')
            base_intrude.pop('waffle_action_contract')
            base.pop('waffle_action_contract')
            np.savez_compressed(root/'clear.npz',human_positions=humans_clear,online_itr=np.asarray(0.),**base)
            np.savez_compressed(root/'intrusion.npz',**base_intrude)
            with self.assertRaisesRegex(RuntimeError,'tracking contract'):
                verify_trace_contract(score_trace_directory(root),True,'other_v1')
            base_intrude['waffle_reward_contract']=np.asarray('paper_eq3_timeout_v2')
            np.savez_compressed(root/'intrusion.npz',**base_intrude)
            with self.assertRaisesRegex(ValueError,'mixed trace provenance for waffle_reward_contract'):
                score_trace_directory(root)
            base['waffle_reward_contract']=np.asarray('paper_eq3_timeout_v2')
            np.savez_compressed(root/'clear.npz',human_positions=humans_clear,online_itr=np.asarray(0.),**base)
            verify_trace_contract(score_trace_directory(root),True,'nearest_v1',reward_contract='paper_eq3_timeout_v2')
            with self.assertRaisesRegex(RuntimeError,'reward contract'):
                verify_trace_contract(score_trace_directory(root),True,'nearest_v1',reward_contract='old')
            base.pop('waffle_reward_contract');base_intrude.pop('waffle_reward_contract')
            np.savez_compressed(root/'clear.npz',human_positions=humans_clear,online_itr=np.asarray(0.),**base)
            base_intrude['checkpoint_manifest_sha256']=np.asarray('other manifest')
            np.savez_compressed(root/'intrusion.npz',**base_intrude)
            with self.assertRaisesRegex(ValueError,'mixed trace provenance for checkpoint_manifest_sha256'):
                score_trace_directory(root)
            base_intrude.pop('checkpoint_manifest_sha256')
            base_intrude['checkpoint_sha256']=np.asarray('other checkpoint')
            np.savez_compressed(root/'intrusion.npz',**base_intrude)
            with self.assertRaisesRegex(ValueError,'mixed trace provenance for checkpoint_sha256'):
                score_trace_directory(root)

    def test_offline_metrics_are_reported_after_float32_aggregate_parity(self):
        episode=[dict(scenario_id='case',paper_itr=float(np.float32(.4)),paper_sd_m=.70000001,
                      paper_intrusion_steps=2,paper_episode_steps=5,paper_sd_sum_m=1.40000002,paper_sd_count=2)]
        offline=dict(trace_count=1,episodes=[dict(scenario_id='case',itr=.4,sd_m=.7,
                      intrusion_steps=2,episode_steps=5,sd_sum_m=1.4,sd_count=2)],
                      all_online_parity=True,mean_episode_itr=.4,pooled_sd_m=.7)
        online=dict(paper_itr=float(np.float32(.4)),paper_sd_m=float(np.float32(.7)))
        itr,sd=verify_and_apply_offline_metrics(episode,offline,online)
        self.assertEqual(itr,.4); self.assertEqual(sd,.7)
        self.assertEqual(episode[0]['paper_itr'],.4)
        self.assertEqual(episode[0]['paper_sd_m'],.7)
        online['paper_itr']=.3
        with self.assertRaisesRegex(RuntimeError,'ITR aggregates disagree'):
            verify_and_apply_offline_metrics(episode,offline,online)

    def test_offline_reconciliation_rejects_duplicate_or_missing_scenarios(self):
        online=dict(paper_itr=.5,paper_sd_m=.7)
        scored=dict(scenario_id='case',itr=.5,sd_m=.7,intrusion_steps=1,
                    episode_steps=2,sd_sum_m=.7,sd_count=1)
        offline=dict(trace_count=2,episodes=[scored,dict(scored)],all_online_parity=True,
                     mean_episode_itr=.5,pooled_sd_m=.7)
        episodes=[dict(scenario_id='case',paper_itr=.5,paper_sd_m=.7)]*2
        with self.assertRaisesRegex(RuntimeError,'duplicate scenario IDs'):
            verify_and_apply_offline_metrics(episodes,offline,online)
        offline=dict(offline,trace_count=1,episodes=[scored])
        with self.assertRaisesRegex(RuntimeError,'count does not match'):
            verify_and_apply_offline_metrics(episodes,offline,online)

    def test_offline_scorer_rejects_incomplete_timestamp_horizon(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            payload=dict(robot_positions=np.zeros((2,2),dtype=np.float32),
                human_positions=np.full((6,1,2),4.,dtype=np.float32),
                human_radii=np.asarray([.3]),human_ids=np.asarray(['person_0']),
                robot_times=np.asarray([2.,2.25]),
                human_times=np.asarray([2.,2.25,2.5,2.75,3.,3.5]),
                robot_radius=np.asarray(.25),future_steps=np.asarray(5),episode_steps=np.asarray(1),policy_dt=np.asarray(.25),scenario_index=np.asarray(0),scenario_id=np.asarray('case'),
                split=np.asarray('validation'),seed=np.asarray(7),lane=np.asarray(0),
                episode_number=np.asarray(1),profile_sha256=np.asarray('profile'),
                checkpoint_sha256=np.asarray('checkpoint'),detector_sha256=np.asarray('detector'),
                model_sdf_sha256=np.asarray('model'),worker_sha256=np.asarray('worker'),
                online_itr=np.asarray(0.),online_sd_m=np.asarray(0.),online_sd_valid=np.asarray(False))
            path=root/'bad-time.npz'
            np.savez_compressed(path,**payload)
            with self.assertRaisesRegex(ValueError,'complete future horizon'):
                score_trace_file(path)

    def test_paper_outcome_rates_are_percentages_and_partition_all_cases(self):
        result = paper_outcome_percentages({"ReachGoal": 3, "Collision": 1, "Timeout": 2}, 6)
        self.assertEqual(result["paper_sr_percent"], 50.0)
        self.assertAlmostEqual(result["paper_cr_percent"], 100.0/6.0)
        self.assertAlmostEqual(result["paper_tr_percent"], 100.0/3.0)
        with self.assertRaisesRegex(ValueError, "must sum to total"):
            paper_outcome_percentages({"ReachGoal": 1, "Collision": 0, "Timeout": 0}, 2)

    def test_navigation_time_and_path_are_success_only(self):
        result = aggregate_success_navigation_metrics([
            {"success": True, "time_s": 8.0, "path_m": 5.0},
            {"success": False, "time_s": 3.0, "path_m": 1.0},
            {"success": False, "time_s": 10.0, "path_m": 12.0},
        ])
        self.assertEqual(result["successful_episode_count"], 1)
        self.assertEqual(result["paper_nt_success_only_s"], 8.0)
        self.assertEqual(result["paper_pl_success_only_m"], 5.0)

    def test_navigation_metrics_are_null_without_successes(self):
        result = aggregate_success_navigation_metrics([
            {"success": False, "time_s": 3.0, "path_m": 1.0},
            {"success": False, "time_s": 10.0, "path_m": 12.0},
        ])
        self.assertEqual(result["successful_episode_count"], 0)
        self.assertIsNone(result["paper_nt_success_only_s"])
        self.assertIsNone(result["paper_pl_success_only_m"])

    def test_pooled_metrics_weight_intrusion_events_and_timesteps(self):
        pooled = aggregate_intrusion_metrics([
            {'paper_itr': .5, 'paper_intrusion_steps': 1, 'paper_episode_steps': 2, 'paper_sd_sum_m': 2.},
            {'paper_itr': .3, 'paper_intrusion_steps': 3, 'paper_episode_steps': 10, 'paper_sd_sum_m': 12.},
        ])
        self.assertEqual(pooled['paper_intrusion_steps'], 4)
        self.assertEqual(pooled['paper_episode_steps'], 12)
        self.assertAlmostEqual(pooled['paper_itr'], (.5+.3)/2)
        self.assertAlmostEqual(pooled['paper_sd_m'], 14/4)


if __name__ == '__main__':
    unittest.main()
