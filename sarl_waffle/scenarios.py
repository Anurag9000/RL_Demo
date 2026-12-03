"""Generate the upstream paper circle-crossing cases for Gazebo."""
import configparser
import numpy as np
from types import SimpleNamespace
from pathlib import Path
from crowd_sim.envs.crowd_sim import CrowdSim
from crowd_sim.envs.utils.robot import Robot


class PaperScenarios:
    def __init__(self, robot_radius=.25, robot_speed=.1, human_speed=1.,
                 time_limit=120, time_step=.25, seed=0, room_area_m2=25.):
        config = configparser.RawConfigParser()
        path = Path(__file__).resolve().parents[1] / "third_party/sarl/crowd_nav/configs/env.config"
        if not config.read(path):
            raise FileNotFoundError(path)
        # Waffle speed makes the original 25 s limit shorter than the minimum
        # straight-line traversal time for the original 8 m route.
        config.set("robot", "radius", str(robot_radius))
        config.set("robot", "v_pref", str(robot_speed))
        config.set("humans", "v_pref", str(human_speed))
        config.set("env", "time_limit", str(int(time_limit)))
        config.set("env", "time_step", str(float(time_step)))
        self.env = CrowdSim()
        half = float(room_area_m2) ** .5 / 2.
        # Circle-crossing starts/goals remain inside the square after adding
        # each agent's physical radius.
        circle_radius = half - max(float(robot_radius), .3) - .04
        if circle_radius <= 0:
            raise ValueError("room is too small for the configured agents")
        config.set("sim", "circle_radius", str(circle_radius))
        self.env.configure(config)
        # Keep held-out cases shared for comparisons while assigning each
        # training seed a reproducible, distinct starting point in the paper
        # training-case sequence.
        self.env.case_counter['train'] = (int(seed) * 100000) % self.env.case_size['train']
        robot = Robot(config, "robot")
        robot.set_policy(SimpleNamespace(multiagent_training=True, kinematics="unicycle",
                                         time_step=float(time_step)))
        self.env.set_robot(robot)
        self.env.time_limit = int(time_limit)

    def generate(self, phase, case=None):
        if phase not in ("train", "val", "test"):
            raise ValueError("invalid upstream split")
        # The upstream generator reseeds the process-global NumPy RNG. Keep
        # its reproducible case sequence without resetting policy exploration.
        random_state = np.random.get_state()
        try:
            self.env.reset(phase, test_case=case)
        finally:
            np.random.set_state(random_state)
        robot = self.env.robot
        case_id = (self.env.case_counter[phase] - 1) % self.env.case_size[phase]
        return dict(id="paper-" + phase + "-" + str(case_id),
                    split="validation" if phase == "val" else phase,
                    robot_start=[float(robot.px),float(robot.py),float(robot.theta)],
                    robot_goal=[float(robot.gx),float(robot.gy)], rectangles_m=[],
                    humans=[dict(start=[float(h.px),float(h.py)], radius=float(h.radius),
                                 speed=float(h.v_pref),
                                 waypoints=[[float(h.gx),float(h.gy)],[float(h.gx),float(h.gy)]])
                            for h in self.env.humans])
