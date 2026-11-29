"""Generate Waffle Pi crossings with an initial refuge on the robot's route."""
import argparse
import json
import random
from pathlib import Path


def sample_case(rng, split, index):
    quarter_turn = rng.randrange(4)
    sign = rng.choice((-1, 1))

    def orient(x, y):
        y *= sign
        return ([x, y], [-y, x], [-x, -y], [y, -x])[quarter_turn]

    y = rng.uniform(-.11, .11)
    start = orient(rng.uniform(-1.12, -.98), y)
    goal = orient(rng.uniform(.53, .67), y)
    crossing_x = rng.uniform(.10, .27)
    legs = [(crossing_x, -1.65, crossing_x, 1.65),
            (-1.65, 1.46, -.70, 1.46),
            (-1.65, -1.46, -.70, -1.46),
            (1.46, -.95, 1.46, .95)]
    humans = []
    for x0, y0, x1, y1 in legs:
        a, b = orient(x0, y0), orient(x1, y1)
        if rng.randrange(2):
            a, b = b, a
        humans.append(dict(start=a, radius=rng.uniform(.26, .30),
                           speed=rng.uniform(.55, .84), waypoints=[b, a]))
    return dict(id=f'crossing-{split}-{index:04d}', split=split,
                robot_start=[*start, quarter_turn*1.5707963267948966],
                robot_goal=goal, humans=humans)


def build(base, worker_sha):
    profile = json.loads(Path(base).read_text())
    if profile['status'] != 'illustrative':
        raise ValueError('Crossing profile must remain illustrative')
    profile['gazebo'].update(sim_no_return_clear=True, worker_sha256=worker_sha,
                             pedestrian_waypoint_dwell_s=18.)
    # Keep documented refuge geometry in force. Scheduled free goals can put
    # pedestrians on the refuge and are a separate, harder regime.
    profile.pop('human_dynamics', None)
    bank = []
    for split, seed in (('train', 80347), ('validation', 47521), ('test', 52149)):
        rng = random.Random(seed)
        bank.extend(sample_case(rng, split, i) for i in range(500))
    profile['scene']['scenarios'] = bank
    profile['mission_note'] = 'Illustrative crossings with protected approaches and retreat space.'
    profile['scenario_bank'] = {'generator': 'generate_waffle_crossings.py', 'per_split': 500,
                                'regime': 'cyclic routes with randomized pedestrian speeds and radii'}
    return profile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base')
    p.add_argument('output', type=Path)
    p.add_argument('--worker-sha', required=True)
    a = p.parse_args()
    with a.output.open('x') as out:
        json.dump(build(a.base, a.worker_sha), out, separators=(',', ':'))
        out.write('\n')


if __name__ == '__main__':
    main()
