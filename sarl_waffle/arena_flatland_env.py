"""Adapter that runs the existing LM-SARL trainer on Arena-Rosnav Flatland.

Arena provides Box2D motion, the Waffle Pi model, LaserScan, odometry, goals,
and reset services. LM-SARL receives only odometry and DR-SPAAM/Kalman tracks;
scene state is used only to place the episode and dynamic pedestrians.
"""
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

import numpy as np

from crowd_sim.envs.utils.action import ActionXY
from crowd_sim.envs.utils.info import Collision, Danger, Nothing, ReachGoal, Timeout
from crowd_sim.envs.utils.state import FullState, JointState, ObservableState
from sarl_waffle.observation import joint_state
from sarl_waffle.lookahead import sarl_swept_reward, swept_observed_clearance
from waffle_pi.detector_engine import DetectorEngine
from waffle_pi.scan_geometry import ScanGeometry
from waffle_pi.tracking import Tracker


ARENA_PHYSICS_STEP_S = 0.01


def retain_synchronized_twist(collector):
    """Keep the twist from the odometry message paired with the scan."""
    process = collector.process_robot_state_msg

    def process_with_twist(message):
        pose, twist = process(message)
        collector._robot_vel = twist
        collector._paired_odom_stamp = message.header.stamp.to_sec()
        return pose, twist

    collector.process_robot_state_msg = process_with_twist


def require_successful_step_service(collector):
    """Fail closed if Arena swallows a failed world-step service transaction."""
    client = collector._sim_step_client
    state = {"success": False, "error": None}

    def checked_client(request):
        try:
            response = client(request)
        except Exception as exc:
            state["error"] = exc
            raise
        if getattr(response, "success", False):
            state["success"] = True
            state["error"] = None
        else:
            state["error"] = RuntimeError("Arena step service returned success=false")
        return response

    collector._sim_step_client = checked_client
    call_service = collector.call_service_takeSimStep

    def call_service_checked(t=None):
        state["success"] = False
        state["error"] = None
        result = call_service(t)
        if not state["success"]:
            error = state["error"]
            raise RuntimeError("Arena did not complete a world step") from error
        return result

    collector.call_service_takeSimStep = call_service_checked


def settle_reset_world(collector, ticks=10, step_s=ARENA_PHYSICS_STEP_S):
    """Advance the freshly spawned Arena scene only through checked steps."""
    for _ in range(ticks):
        collector.call_service_takeSimStep(step_s)


def set_sarl_final_goal(collector, goal_pose):
    """Keep Arena's planner subgoal from replacing SARL's episode goal."""
    collector._subgoal = goal_pose


def set_physical_collision_radius(env, radius):
    """Use the Waffle footprint for contact termination, retaining safe_dist."""
    env.reward_calculator.robot_radius = float(radius)


def classify_initial_terminal(scan_ranges, robot_pose, goal_pose,
                              collision_radius, goal_radius):
    """Mirror Arena/SARL terminal thresholds before the first policy action.

    Arena's reward rule uses the nearest processed scan return for collision;
    SARL uses center distance < robot radius for goal arrival. Collision takes
    precedence when both predicates hold, matching CrowdSim's step ordering.
    """
    ranges = np.asarray(scan_ranges, dtype=np.float64)
    if ranges.size and np.min(ranges) <= float(collision_radius):
        return Collision()
    distance = math.hypot(float(goal_pose.x) - float(robot_pose.x),
                          float(goal_pose.y) - float(robot_pose.y))
    if distance < float(goal_radius):
        return ReachGoal()
    return None


def validate_flatland_sensor_timing(scan_stamp, odom_stamp, sim_time,
                                    sync_slop=0.05, max_scan_age=0.20,
                                    max_future_age=0.10):
    """Reject stale or mismatched scan/odometry pairs using ROS sim time.

    Arena's collector uses a 50 ms approximate-time slop. The Waffle LDS
    publishes at 10 Hz, so a scan more than two periods behind the current
    stepped-world clock is too old to represent the observation at this policy
    decision. Flatland sensor and odometry stamps can advance before the
    separate /clock callback; allow up to 100 ms of bounded clock lag,
    independently of the scan/odometry pairing tolerance.
    """
    values = (scan_stamp, odom_stamp, sim_time, sync_slop, max_scan_age,
              max_future_age)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("non-finite Flatland sensor timestamp")
    skew = abs(float(scan_stamp) - float(odom_stamp))
    age = float(sim_time) - float(scan_stamp)
    if skew > sync_slop:
        raise ValueError("scan/odometry skew %.6f s exceeds %.6f s" % (skew, sync_slop))
    if age < -max_future_age or age > max_scan_age:
        raise ValueError("scan age %.6f s is outside [%.6f, %.6f] s" %
                         (age, -max_future_age, max_scan_age))
    return skew, max(0.0, age)


def validate_post_reset_scan(scan_stamp, reset_scan_floor):
    """Require reset's first policy scan to come from after scene replacement."""
    stamp, floor = float(scan_stamp), float(reset_scan_floor)
    if not math.isfinite(stamp) or not math.isfinite(floor):
        raise ValueError("non-finite Flatland reset scan timestamp")
    if stamp <= floor:
        raise ValueError("Flatland scan does not advance beyond the reset boundary")


class PaperArenaFlatland:
    """PaperGazebo-compatible runner backed by the pinned Arena Flatland env."""

    def __init__(self, config, args, device, output, scenarios, robot):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.room_area_m2 = float(config.fidelity["scene"]["arena_half_extent_m"]) ** 2 * 4.
        self._start_isolated_arena()
        try:
            import rospy
            import rospkg
            from geometry_msgs.msg import Pose2D
            from rl_agent.envs.flatland_gym_env import FlatlandEnv
            from task_generator.robot_manager import RobotManager
        except ImportError as exc:
            self._stop_arena()
            raise RuntimeError(
                "Arena backend requires the pinned Arena catkin workspace, ROS Noetic, "
                "and its Python dependencies to be sourced"
            ) from exc

        self.rospy = rospy
        self.Pose2D = Pose2D
        self.cfg, self.args, self.robot = config, args, robot
        self.scenarios = scenarios
        self.time_limit = float(config.env.time_limit)
        self.time_step = float(config.env.time_step)
        self.physics_step_s = ARENA_PHYSICS_STEP_S
        self.sensor_sync_slop_s = 0.05  # pinned Arena ObservationCollector setting
        self.sensor_max_age_s = 0.20   # two 10 Hz LDS periods
        self.global_time = 0.0
        self.case_size = {"val": 100, "test": 1000}
        self.current = None
        self.last_sensor_summary = {}
        self._reset_scan_floor = None
        self.human_radius = float(config.humans.radius)
        self.track_slots = max(5, int(config.sim.human_num))
        self.tracker = Tracker(self.track_slots)

        # Keep Arena's physics at 0.01 s and its 10 Hz scan. The SARL control
        # interval is the configured sweep interval, implemented by stepping
        # the world for that duration while holding the action.
        if not math.isclose(1.0 / self.time_step, round(1.0 / self.time_step), rel_tol=0, abs_tol=1e-8):
            raise ValueError("Arena control interval must divide one second exactly")
        rospy.set_param("/train_mode", True)
        rospy.set_param("/robot_action_rate", 1.0 / self.time_step)
        rospy.set_param("/model", "waffle_pi")
        rospy.set_param("/task_mode", "scenario")
        # Match Arena's dedicated training launch: it does not wait for the
        # legacy move_base/make_plan service that the headless launch omits.
        rospy.set_param("/_dedicated_train_launch", True)

        arena = Path(rospkg.RosPack().get_path("simulator_setup"))
        drl = Path(rospkg.RosPack().get_path("arena_local_planner_drl"))
        self.scenario_file = self.output / "arena_scenario.json"
        self.scenario_file.parent.mkdir(parents=True, exist_ok=True)
        self.scenario_file.write_text(json.dumps({"scenarios": [self._empty_scenario()]}) + "\n")
        self.model_dir = self.output / "arena_models"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        paths = {
            "robot_setting": str(arena / "robot" / "waffle_pi.model.yaml"),
            "robot_as": str(drl / "configs" / "default_settings_waffle_pi.yaml"),
            "scenario": str(self.scenario_file),
        }
        max_steps = int(math.ceil(self.time_limit / self.time_step)) + 2
        try:
            # start_arena_flatland.launch already spawns the pinned waffle_pi
            # model. Let RobotManager use its services without trying to add a
            # second model with the same name.
            from unittest.mock import patch
            with patch.object(RobotManager, "_spawn_robot", lambda _self, _path: None):
                self.env = FlatlandEnv(
                    "", "rule_00", False, goal_radius=self.cfg.robot.radius,
                    max_steps_per_episode=max_steps, train_mode=True,
                    task_mode="scenario", PATHS=paths, curr_stage=0,
                )
        except Exception:
            self._stop_arena()
            raise
        if type(self.env.task).__name__ != "ScenerioTask":
            raise RuntimeError("Pinned Arena checkout did not create its expected scenario task")
        self.obstacles = self.env.task.obstacles_manager
        self.robot_manager = self.env.task.robot_manager
        # Arena's upstream reward radius is the configured robot radius plus
        # 7.5 cm. Keep its safe-distance shaping margin, but only end a SARL
        # episode for collision at the physical Waffle Pi footprint radius.
        set_physical_collision_radius(self.env, self.cfg.robot.radius)
        # Keep Arena's reward terminal predicate aligned with SARL's
        # reach_destination threshold, which is the robot footprint radius.
        self.env.reward_calculator.goal_radius = float(self.cfg.robot.radius)
        # Arena's internal synchronizer discards the twist returned alongside
        # the paired odometry pose. Retain it when that same message is read.
        retain_synchronized_twist(self.env.observation_collector)
        # The pinned collector logs and swallows ROS service exceptions. A
        # failed world step must not be counted as one policy-time interval.
        require_successful_step_service(self.env.observation_collector)
        self._next_case = None
        self._goal_pose = None
        self.env.task = _PaperTask(self)

        self.engine = None
        self.geometry = None
        self.detector = config.fidelity["detector"]
        self.engine_args = args
        self.device = device

    @staticmethod
    def _empty_scenario():
        return {
            "scene_name": "empty_bootstrap", "repeats": 2,
            "dynamic_obstacles": {}, "static_obstacles": {},
            "robot": {"start_pos": [0.0, 0.0, 0.0], "goal_pos": [1.0, 0.0, 0.0]},
            "watchers": {},
        }

    def _start_isolated_arena(self):
        """Start one headless ROS master and Arena world for this training run."""
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        os.environ["ROS_MASTER_URI"] = "http://127.0.0.1:%d" % port
        os.environ["ROS_HOSTNAME"] = "127.0.0.1"
        self._roslaunch_log = (self.output / "arena_roslaunch.log").open("w")
        command = [
            "roslaunch", "-p", str(port), "arena_bringup", "start_arena_flatland.launch",
            "model:=waffle_pi", "train_mode:=true", "show_viz:=false", "use_rviz:=false",
            "map_file:=waffle_train_%dm2" % int(round(self.room_area_m2)), "enable_pedsim:=false",
        ]
        try:
            self.roslaunch = subprocess.Popen(
                command, stdout=self._roslaunch_log, stderr=subprocess.STDOUT,
                env=os.environ.copy(), start_new_session=True,
            )
        except OSError as exc:
            self._roslaunch_log.close()
            raise RuntimeError("roslaunch is unavailable; source/build the pinned Arena Noetic workspace") from exc
        deadline = time.monotonic() + 180.0
        try:
            import rospy
            while time.monotonic() < deadline:
                if self.roslaunch.poll() is not None:
                    raise RuntimeError("Arena roslaunch exited; see arena_roslaunch.log")
                try:
                    rospy.wait_for_service("/static_map", timeout=2.0)
                    rospy.wait_for_service("/step_world", timeout=2.0)
                    return
                except Exception:
                    time.sleep(0.5)
            raise TimeoutError("Arena did not expose /static_map and /step_world within 180 seconds")
        except Exception:
            self._stop_arena()
            raise

    def _human_model(self, index, person):
        """Create a two-leg Flatland pedestrian moved by Arena's Tween2 plugin."""
        import yaml

        name = "ped_%02d" % index
        start = [float(person["start"][0]), float(person["start"][1]), 0.0]
        goal = person["waypoints"][0]
        waypoint = [float(goal[0]) - start[0], float(goal[1]) - start[1], 0.0]
        # Two 0.13 m leg footprints separated by 0.30 m give LiDAR a
        # pedestrian-like two-return shape. Keep both on Tween2's moving body.
        document = {
            "bodies": [
                {"name": "base", "pose": [0, 0, 0], "type": "dynamic",
                 "color": [0.5, 0.3, 0.2, 1.0],
                 "footprints": [
                     {"type": "circle", "radius": 0.13, "center": [0, 0.15],
                      "density": 1, "friction": 0.1, "restitution": 0,
                      "layers": ["all"], "collision": True},
                     {"type": "circle", "radius": 0.13, "center": [0, -0.15],
                      "density": 1, "friction": 0.1, "restitution": 0,
                      "layers": ["all"], "collision": True},
                 ]},
            ],
            "plugins": [{
                "type": "Tween2", "name": "Tween2 Plugin",
                "linear_velocity": float(person["speed"]),
                "move_to_start_pos_topic": "/obstacle_%s_00/move_to_start_pos" % name,
                "waypoints": [waypoint], "is_waypoint_relative": True,
                "mode": "yoyo", "body": "base", "trigger_zones": [],
                "robot_odom_topic": "/odom",
            }],
        }
        path = self.model_dir / (name + ".model.yaml")
        path.write_text(yaml.safe_dump(document, sort_keys=False))
        return path, start

    def _static_rectangle_model(self, index, rectangle):
        """Write a collidable Flatland polygon equivalent to a Gazebo rectangle."""
        import yaml

        x0, y0, x1, y1 = map(float, rectangle)
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
            raise ValueError("invalid scenario rectangle")
        cx, cy = (x0 + x1) / 2., (y0 + y1) / 2.
        document = {
            "bodies": [{
                "name": "static_object", "pose": [0, 0, 0], "type": "static",
                "color": [0.2, 0.8, 0.2, 0.75],
                "footprints": [{
                    "type": "polygon",
                    "points": [[x0-cx, y0-cy], [x1-cx, y0-cy],
                               [x1-cx, y1-cy], [x0-cx, y1-cy]],
                    "layers": ["all"], "collision": True,
                    "density": 1, "friction": 0.1, "restitution": 0,
                    "sensor": False,
                }],
            }],
        }
        path = self.model_dir / ("static_rectangle_%02d.model.yaml" % index)
        path.write_text(yaml.safe_dump(document, sort_keys=False))
        return path, [cx, cy, 0.]

    def _reset_episode(self):
        from std_msgs.msg import Empty

        case = self._next_case
        if case is None:
            raise RuntimeError("Arena reset has no generated episode case")
        # The task reset runs after FlatlandEnv's reset machinery. Capture the
        # latest pre-replacement sensor stamp here so a queued observation from
        # the prior scene cannot pass the ordinary 200 ms age test.
        prior_stamp = getattr(self.env.observation_collector, "_scan_stamp", None)
        self._reset_scan_floor = (
            float(prior_stamp) if prior_stamp is not None else None
        )
        self.obstacles.remove_obstacles()
        self.robot_manager.set_start_pos_goal_pos(
            self.Pose2D(*[float(v) for v in case["robot_start"]]),
            self.Pose2D(float(case["robot_goal"][0]), float(case["robot_goal"][1]), 0.0),
        )
        move_publishers = []
        for index, rectangle in enumerate(case.get("rectangles_m", [])):
            model, center = self._static_rectangle_model(index, rectangle)
            before = len(self.obstacles.obstacle_name_list)
            self.obstacles.register_obstacles(1, str(model), center)
            if len(self.obstacles.obstacle_name_list) != before + 1:
                raise RuntimeError("Arena failed to spawn static rectangle %d" % index)
        for index, person in enumerate(case["humans"]):
            model, start = self._human_model(index, person)
            before = len(self.obstacles.obstacle_name_list)
            topic = "/obstacle_ped_%02d_00/move_to_start_pos" % index
            publisher = self.rospy.Publisher(topic, Empty, queue_size=1)
            self.obstacles.register_obstacles(1, str(model), start)
            if len(self.obstacles.obstacle_name_list) != before + 1:
                raise RuntimeError("Arena failed to spawn pedestrian model %d" % index)
            move_publishers.append(publisher)

        # This model uses empty trigger_zones, so Arena Tween2 marks it active
        # during plugin initialization. The reset message rewinds it to its
        # declared start pose and preserves that active state. The following
        # ten 0.01 s physics ticks therefore advance pedestrians for 0.1 s
        # before SARL receives the first observation; retain this timing in the
        # episode manifest/probe rather than describing it as a stationary wait.
        for publisher in move_publishers:
            deadline = time.monotonic() + 5.0
            while publisher.get_num_connections() == 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            if publisher.get_num_connections() == 0:
                raise RuntimeError("Arena Tween2 pedestrian did not subscribe to its start topic")
            publisher.publish(Empty())
        # Use the checked public collector method. Calling its raw service
        # proxy would bypass the wrapper above and could silently shorten the
        # documented 0.1 s spawn-settling interval after a failed tick.
        settle_reset_world(self.env.observation_collector)
        with (self.output / "episode_scenarios.jsonl").open("a") as handle:
            handle.write(json.dumps(case) + "\n")
        return {"scenario_id": case["id"]}

    def _ensure_detector(self, scan):
        if self.engine is not None:
            return
        self.geometry = ScanGeometry.from_metadata(
            len(scan.ranges), float(scan.angle_min), float(scan.angle_max), float(scan.angle_increment)
        )
        settings = self.detector
        weights = getattr(self.engine_args, "waffle_detector_weights", None)
        if not weights:
            raise ValueError("--waffle-detector-weights is required for Arena SARL observations")
        self.engine = DetectorEngine(
            weights, settings["model"], str(self.device), settings["stride"],
            settings["confidence"], settings["max_range"], self.geometry,
        )

    def _observe(self):
        collector = self.env.observation_collector
        # Drain all currently available matched pairs; using the oldest pair
        # can feed observations from an earlier part of the control interval.
        collector._first_sync_obs = False
        scan = collector._scan
        pose = collector._robot_pose
        twist = collector._robot_vel
        if len(scan.ranges) == 0 or not math.isfinite(float(collector._scan_stamp)):
            raise RuntimeError("Arena has not produced a timestamped LaserScan")
        self._ensure_detector(scan)
        stamp = float(collector._scan_stamp)
        freshness_floor = self.tracker.stamp
        if self._reset_scan_floor is not None:
            freshness_floor = (self._reset_scan_floor if freshness_floor is None else
                               max(float(freshness_floor), self._reset_scan_floor))
        if freshness_floor is not None and stamp <= freshness_floor:
            # ROS callbacks may arrive after the step service returns. Give
            # the collector a bounded opportunity to pair the already-published
            # scan and odometry without advancing the simulation again.
            deadline = time.monotonic() + 2.0
            while stamp <= freshness_floor and time.monotonic() < deadline:
                paired_scan, paired_pose = collector.get_sync_obs()
                if paired_scan is not None and paired_pose is not None:
                    collector._scan, collector._robot_pose = paired_scan, paired_pose
                    scan, pose, twist = paired_scan, paired_pose, collector._robot_vel
                    stamp = float(collector._scan_stamp)
                if stamp <= freshness_floor:
                    time.sleep(0.01)
            if stamp <= freshness_floor:
                raise RuntimeError(
                    "Arena observation failed sensor freshness validation: "
                    "no scan newer than tracker/reset boundary"
                )
        odom_stamp = getattr(collector, "_paired_odom_stamp", None)
        try:
            skew, age = validate_flatland_sensor_timing(
                stamp, odom_stamp, self.rospy.Time.now().to_sec(),
                self.sensor_sync_slop_s, self.sensor_max_age_s,
            )
            if self._reset_scan_floor is not None:
                validate_post_reset_scan(stamp, self._reset_scan_floor)
        except (TypeError, ValueError) as exc:
            self.last_sensor_summary = {
                "scan_stamp_s": stamp,
                "paired_odom_stamp_s": odom_stamp,
                "sim_time_s": self.rospy.Time.now().to_sec(),
                "timing_error": str(exc),
            }
            raise RuntimeError("Arena observation failed sensor freshness validation") from exc
        raw = np.asarray(scan.ranges, dtype=np.float32)
        valid = np.isfinite(raw) & (raw >= float(scan.range_min)) & (raw <= float(scan.range_max)) & (raw > 0.)
        self.last_sensor_summary = {
            "scan_beams": int(len(raw)),
            "valid_returns": int(valid.sum()),
            "nearest_return_m": float(raw[valid].min()) if valid.any() else None,
            "scan_stamp_s": stamp,
            "paired_odom_stamp_s": odom_stamp,
            "scan_age_s": age,
            "scan_odom_skew_s": skew,
        }
        try:
            local = self.engine.detect(
                scan.ranges, float(scan.range_min), float(scan.range_max),
                max_detections=self.track_slots,
            )
            self.last_sensor_summary["detector_centers"] = int(len(local))
            self.last_sensor_summary["detector_candidates"] = self.engine.last_raw_candidates
            self.last_sensor_summary["detector_max_confidence"] = self.engine.last_max_confidence
            self.last_sensor_summary["detector_kept"] = self.engine.last_kept_candidates
            self.last_sensor_summary["detector_in_range"] = self.engine.last_range_candidates
            self.last_sensor_summary["detector_capacity_dropped"] = self.engine.last_capacity_dropped
            self.last_sensor_summary["detector_candidate_ranges_m"] = self.engine.last_kept_range_m
            theta = float(pose.theta)
            c, s = math.cos(theta), math.sin(theta)
            world = local @ np.asarray([[c, s], [-s, c]], dtype=np.float32)
            world += np.asarray([float(pose.x), float(pose.y)], dtype=np.float32)
            self.tracker.update(world, stamp)
            if self.tracker.overflow:
                raise RuntimeError(
                    "Arena tracker capacity exceeded: detections=%d slots=%d active=%d" %
                    (len(world), len(self.tracker.state),
                     int(np.isfinite(self.tracker.last).sum()))
                )
        except ValueError as exc:
            self.last_sensor_summary["detector_error"] = str(exc)
            raise RuntimeError("Arena scan or tracker observation is invalid") from exc

        # This pinned Flatland DiffDrive plugin publishes Box2D's world-frame
        # velocity in odometry twist, despite the usual ROS child-frame rule.
        vx, vy = float(twist.linear.x), float(twist.linear.y)
        theta = float(pose.theta)
        if self._goal_pose is None:
            raise RuntimeError("Arena SARL observation has no episode goal")
        set_sarl_final_goal(collector, self._goal_pose)
        goal = self._goal_pose
        robot_node = np.asarray([
            pose.x, pose.y, self.cfg.robot.radius, goal.x, goal.y,
            self.cfg.robot.v_pref, theta,
        ], dtype=np.float32)
        observation = {
            "robot_node": robot_node,
            "temporal_edges": np.asarray([vx, vy], dtype=np.float32),
            "visible_masks": self.tracker.seen.copy(),
        }
        self.current = joint_state(
            observation, self.tracker, self.human_radius, retain_predicted=True,
            max_range=self.cfg.robot.sensor_range,
            static_scan=(raw, float(scan.angle_min), float(scan.angle_increment),
                         float(scan.range_min), float(scan.range_max)),
            scan_pose=(float(pose.x), float(pose.y), float(pose.theta)),
            robot_radius=self.cfg.robot.radius,
        )
        return self.current

    def reset(self, phase, case_index=None):
        retry_case_index = case_index
        self.last_reset_sensor_retries = 0
        if not hasattr(self, "last_sensor_summary"):
            self.last_sensor_summary = {}
        for attempt in range(3):
            case = self.scenarios.generate(phase, case=retry_case_index)
            self._next_case = case
            if self.engine is not None:
                self.engine.reset()
            self.tracker = Tracker(self.track_slots)
            self.global_time = 0.0
            expected = case["robot_goal"]
            self._goal_pose = self.Pose2D(float(expected[0]), float(expected[1]), 0.0)
            # FlatlandEnv.reset() itself collects an observation. Arena's
            # default collector returns the first matched pair in its queue,
            # which can be stale after reset-time world stepping. SARL always
            # requires the newest pair, including for the initial observation.
            self.env.observation_collector._first_sync_obs = False
            # Do not move freshly spawned pedestrians for a full policy
            # interval before SARL's first action. The task's 0.1 s
            # spawn-settling interval remains part of simulator reset.
            collector = self.env.observation_collector
            from unittest.mock import patch
            with patch.object(collector, "call_service_takeSimStep",
                              lambda *_args, **_kwargs: None):
                self.env.reset()
            # The plan manager can publish an intermediate navigation
            # subgoal for long routes. Restore SARL's requested endpoint.
            set_sarl_final_goal(collector, self._goal_pose)
            try:
                state = self._observe()
            except RuntimeError as exc:
                # Under host scheduling delays the first post-reset scan may
                # already exceed the strict 200 ms age bound. Never relax the
                # bound or act on that scan: reset the *same deterministic
                # scenario* and obtain another fresh synchronized pair. If
                # three attempts fail, preserve the original fail-closed
                # exception so the caller cannot train on invalid input.
                if "sensor freshness validation" not in str(exc) or attempt == 2:
                    self.last_sensor_summary["reset_sensor_retry_count"] = self.last_reset_sensor_retries
                    raise
                self.last_reset_sensor_retries += 1
                self.last_sensor_summary["reset_sensor_retry_count"] = self.last_reset_sensor_retries
                try:
                    retry_case_index = int(case["id"].rsplit("-", 1)[1])
                except (KeyError, ValueError, AttributeError):
                    raise RuntimeError(
                        "cannot retry stale Flatland reset without a stable scenario index"
                    ) from exc
                continue
            self._reset_scan_floor = None
            self._initial_outcome = classify_initial_terminal(
                collector._scan.ranges, collector._robot_pose, self._goal_pose,
                self.cfg.robot.radius, self.cfg.robot.radius,
            )
            self.last_sensor_summary["reset_sensor_retry_count"] = self.last_reset_sensor_retries
            return state
        raise RuntimeError("unreachable Flatland reset retry state")

    def step(self, action):
        # A terminal state can already exist at the first valid reset
        # observation (for example, a spawn overlap). Emit that outcome before
        # publishing a policy command or advancing physics.
        initial_outcome = getattr(self, "_initial_outcome", None)
        if initial_outcome is not None:
            self._initial_outcome = None
            reward = -0.25 if isinstance(initial_outcome, Collision) else 1.0
            # No command was published and no physics step occurred. Tell the
            # SARL collector not to turn the selected (but unapplied) action
            # into a replay transition.
            initial_outcome.action_executed = False
            return self.current, reward, True, initial_outcome
        if self.global_time >= self.time_limit:
            return self.current, 0.0, True, Timeout()
        v, w = float(action.v), float(action.r) / self.time_step
        set_sarl_final_goal(self.env.observation_collector, self._goal_pose)
        _, _, done, arena_info = self.env.step(np.asarray([v, w], dtype=np.float32))
        self.global_time += self.time_step
        state = self._observe()

        # Preserve SARL's upstream terminal classes and shaping. Arena provides
        # physical collision/goal detection, while humans remain policy-visible
        # only through LiDAR detections and the tracker.
        reason = arena_info.get("done_reason") if isinstance(arena_info, dict) else None
        if done and reason == 1:
            return state, -0.25, True, Collision()
        if done and reason == 2:
            return state, 1.0, True, ReachGoal()
        if done:
            return state, 0.0, True, Timeout()
        if self.global_time >= self.time_limit:
            return state, 0.0, True, Timeout()
        clearances = [
            math.hypot(h.px - state.self_state.px, h.py - state.self_state.py)
            - h.radius - state.self_state.radius
            for h in state.human_states
        ]
        clearance = min(clearances, default=float("inf"))
        if clearance < 0.2:
            return state, (clearance - 0.2) * 0.5 * self.time_step, False, Danger(clearance)
        return state, 0.0, False, Nothing()

    def onestep_lookahead(self, action):
        policy = self.robot.policy
        own = policy.propagate(self.current.self_state, action)
        humans = [policy.propagate(h, ActionXY(h.vx, h.vy)) for h in self.current.human_states]
        clearance = swept_observed_clearance(
            self.current.self_state, action, self.current.human_states,
            self.time_step, self.physics_step_s)
        reward = sarl_swept_reward(policy, self.scenarios.env.config, own, clearance)
        return humans, reward, False, Nothing()

    def close(self):
        close = getattr(self.env, "close", None)
        if close:
            close()
        self._stop_arena()

    def _stop_arena(self):
        proc = getattr(self, "roslaunch", None)
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
                proc.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=10)
                except Exception:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        log = getattr(self, "_roslaunch_log", None)
        if log is not None and not log.closed:
            log.close()


class _PaperTask:
    """Use Arena's real map, spawn, move, and delete services per SARL case."""
    def __init__(self, owner):
        self.owner = owner

    def reset(self):
        return self.owner._reset_episode()
