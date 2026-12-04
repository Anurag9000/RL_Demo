"""Generate paper circle-crossing cases for the SARL simulator adapters."""
import configparser
import math
import numpy as np
from types import SimpleNamespace
from pathlib import Path
from crowd_sim.envs.crowd_sim import CrowdSim
from crowd_sim.envs.utils.human import Human
from crowd_sim.envs.utils.robot import Robot


# Match the initial-placement reserve used by the imitation teachers. This
# constrains reset geometry only; it does not change SARL reward semantics or
# the simulator's physical collision geometry.
RESET_CLEARANCE_M = 0.15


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
        # Two disjoint 500-case held-out banks fit within CrowdSim's reserved
        # 1000-case test seed capacity, leaving train seed offsets unchanged.
        config.set("env", "test_size", "1000")
        self.env = CrowdSim()
        half = float(room_area_m2) ** .5 / 2.
        # SARL's train/validation reset uses five circle-crossing humans on
        # one shared circle. In compact rooms the upstream per-axis noise and
        # 0.2 m discomfort rejection make valid five-agent layouts vanish.
        # Keep the circle inside the room and omit that unbounded noise below.
        human_radius = .3
        wall_margin = .04
        circle_radius = half - max(float(robot_radius), human_radius) - wall_margin
        if circle_radius <= 0:
            raise ValueError("room is too small for the configured agents")
        config.set("sim", "circle_radius", str(circle_radius))
        square_width = 2. * (half - human_radius - wall_margin)
        if square_width <= 0:
            raise ValueError("room has no usable square-crossing area")
        config.set("sim", "square_width", str(square_width))
        self.env.configure(config)
        self.room_half_extent = half
        # Keep held-out cases shared for comparisons while assigning each
        # training seed a reproducible, distinct starting point in the paper
        # training-case sequence.
        self.env.case_counter['train'] = (int(seed) * 100000) % self.env.case_size['train']
        self.last_case_id = None
        self.last_case_seed = None
        robot = Robot(config, "robot")
        robot.set_policy(SimpleNamespace(multiagent_training=True, kinematics="unicycle",
                                         time_step=float(time_step)))
        self.env.set_robot(robot)
        self.env.time_limit = int(time_limit)
        # Upstream SARL samples five agents sequentially with an unbounded
        # rejection loop. In a 5 m^2 room that can deadlock for some valid
        # seeds. Retain its five-person circle-crossing task, but place the
        # initial centers jointly in the two robot-clear arcs.
        self.env.generate_random_human_position = self._generate_compact_circle_crossing

    def _generate_compact_circle_crossing(self, human_num, rule):
        if rule != "circle_crossing":
            raise ValueError("the SARL Waffle sweep requires circle-crossing scenarios")
        radius = float(self.env.circle_radius)
        robot_radius = float(self.env.robot.radius)
        human_radius = float(self.env.config.getfloat("humans", "radius"))
        room_half = float(self.room_half_extent)
        epsilon = 1e-3
        reset_margin = float(self.env.discomfort_dist)
        human_separation = 2. * human_radius + reset_margin + epsilon
        robot_separation = robot_radius + human_radius + reset_margin + epsilon
        if human_num < 1 or human_num > 6:
            raise ValueError("compact circle-crossing placement supports one to six humans")
        human_step = math.degrees(2. * math.asin(min(1., human_separation / (2. * radius))))
        robot_exclusion = math.degrees(2. * math.asin(min(1., robot_separation / (2. * radius))))
        # Arrange the robot and people as consecutive points on the shared
        # circle. The previous two-opposite-arcs construction only checked
        # millimetre body non-overlap: it ignored the .04 m reset margin set
        # in generate(), leaving some 5 m^2 starts at near-contact. Sampling
        # the available angular slack preserves the circle-crossing task and
        # guarantees the configured robot-human and human-human clearances.
        minimum_gaps = np.asarray(
            [math.radians(robot_exclusion)]
            + [math.radians(human_step)] * (human_num - 1)
            + [math.radians(robot_exclusion)], dtype=np.float64)
        slack = 2. * math.pi - float(minimum_gaps.sum())
        if slack < -1e-7:
            raise ValueError("room is too small for configured SARL circle-crossing reset margin")
        if slack < 0.:
            slack = 0.
        # CrowdSim.reset() always places the robot at (0, -radius), which
        # leaves only the humans' 4 cm wall margin at the robot spawn.  The
        # Gazebo stopping/turning gate requires robot-radius + its 15 cm
        # reserve, so this geometry can make every first action inadmissible
        # and permanently pin the robot at the wall.  Keep the paper circle
        # radius (and therefore the exact start-to-goal distance) but choose
        # a reproducibly sampled point on it with the configured robot wall
        # reserve.  The goal remains antipodal and the robot faces it.
        robot_wall_center_limit = room_half - robot_radius - reset_margin
        candidate_angles = np.linspace(0., 2. * math.pi, 8192, endpoint=False)
        wall_safe_angles = candidate_angles[
            (np.abs(radius * np.cos(candidate_angles)) <= robot_wall_center_limit + 1e-12)
            & (np.abs(radius * np.sin(candidate_angles)) <= robot_wall_center_limit + 1e-12)
        ]
        if wall_safe_angles.size == 0:
            raise ValueError("room cannot fit the robot with the configured reset wall clearance")
        robot_angle = float(np.random.choice(wall_safe_angles))
        robot_x, robot_y = radius * math.cos(robot_angle), radius * math.sin(robot_angle)
        self.env.robot.set(robot_x, robot_y, -robot_x, -robot_y, 0., 0.,
                           math.atan2(-robot_y, -robot_x))
        gaps = minimum_gaps + slack * np.random.dirichlet(np.ones(human_num + 1))
        angles = []
        for gap in gaps[:-1]:
            robot_angle += float(gap)
            angles.append(robot_angle)
        np.random.shuffle(angles)
        self.env.humans = []
        for angle in angles:
            human = Human(self.env.config, "humans")
            x, y = radius * math.cos(angle), radius * math.sin(angle)
            human.set(x, y, -x, -y, 0., 0., 0.)
            self.env.humans.append(human)

    def generate(self, phase, case=None):
        if phase not in ("train", "val", "test"):
            raise ValueError("invalid upstream split")
        # The upstream generator reseeds the process-global NumPy RNG. Keep
        # its reproducible case sequence without resetting policy exploration.
        random_state = np.random.get_state()
        # Use the teacher's 0.15 m social-clearance reserve for initial
        # placement. The 0.2 m SARL discomfort is a reward threshold, not a
        # physical collision threshold; restore it immediately after reset.
        discomfort = self.env.discomfort_dist
        try:
            self.env.discomfort_dist = RESET_CLEARANCE_M
            self.env.reset(phase, test_case=case)
        finally:
            self.env.discomfort_dist = discomfort
            np.random.set_state(random_state)
        robot = self.env.robot
        case_id = (self.env.case_counter[phase] - 1) % self.env.case_size[phase]
        self.last_case_id = "paper-" + phase + "-" + str(case_id)
        self.last_case_seed = self.env.last_case_seed
        # Preserve the paper circle-crossing cases as the majority family and
        # add a reproducible static-block variant to every split. The block is
        # centered on the nominal crossing line; all spawn/goal generation,
        # people count/radius/speed, room bounds, and episode clocks remain the
        # same. Three in four cases stay unmodified for direct comparison.
        layout_id = case_id if case is None else int(case)
        obstacle_case = layout_id % 4 == 3
        self.last_case_family = "static_block" if obstacle_case else "circle_crossing"
        rectangles = []
        if obstacle_case:
            half_width = min(.12, self.room_half_extent * .11)
            half_length = min(.34, self.room_half_extent * .31)
            if (layout_id // 4) % 2:
                rectangles = [[-half_length, -half_width, half_length, half_width]]
            else:
                rectangles = [[-half_width, -half_length, half_width, half_length]]
        return dict(id=self.last_case_id,
                    split="validation" if phase == "val" else phase,
                    scenario_seed=self.last_case_seed,
                    family=self.last_case_family,
                    robot_start=[float(robot.px),float(robot.py),float(robot.theta)],
                    robot_goal=[float(robot.gx),float(robot.gy)], rectangles_m=rectangles,
                    humans=[dict(start=[float(h.px),float(h.py)], radius=float(h.radius),
                                 speed=float(h.v_pref),
                                 waypoints=[[float(h.gx),float(h.gy)],[float(h.gx),float(h.gy)]])
                            for h in self.env.humans])
