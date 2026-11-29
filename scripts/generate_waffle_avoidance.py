"""Generate split-specific Waffle Pi static, dynamic, and mixed scenarios."""
import argparse
import json
import math
import random
from pathlib import Path

FAMILIES = ('static', 'dynamic', 'mixed')
SPLIT_BOXES = {
    'train': ((-.18, -.25, .18, .25),),
    'validation': ((-.26, -.31, .10, .34),),
    'test': ((-.34, -.42, -.04, .14), (.19, .03, .37, .42)),
}


def sample(rng, split, index):
    family = FAMILIES[index % len(FAMILIES)]
    quarter = rng.randrange(4)
    mirror = rng.choice((-1, 1))

    def orient(x, y):
        y *= mirror
        return ([x, y], [-y, x], [-x, -y], [y, -x])[quarter]

    rectangles = []
    if family != 'dynamic':
        for x0, y0, x1, y1 in SPLIT_BOXES[split]:
            a, b = orient(x0, y0), orient(x1, y1)
            rectangles.append([min(a[0], b[0]), min(a[1], b[1]),
                               max(a[0], b[0]), max(a[1], b[1])])

    start = orient(rng.uniform(-1.5, -1.30), rng.uniform(-.15, .15))
    goal = orient(rng.uniform(1.30, 1.5), rng.uniform(-.15, .15))
    bearing = quarter * math.pi / 2 + rng.uniform(-.85, .85)
    crossing_x = rng.uniform(.05, .30) if family == 'dynamic' else rng.uniform(.88, .96)
    legs = [(crossing_x, -1.65, crossing_x, 1.65),
            (-1.72, 1.6, -.88, 1.6), (-1.72, -1.6, -.88, -1.6),
            (1.77, 1.63, 1.56, 1.63)]
    humans = []
    for i, (x0, y0, x1, y1) in enumerate(legs):
        a, b = orient(x0, y0), orient(x1, y1)
        if rng.randrange(2):
            a, b = b, a
        speed = rng.uniform(.30, .52)
        if family == 'static':
            if not i:
                a = orient(.8, 1.74)
            b = a
            speed = 0.
        humans.append(dict(start=a, radius=rng.uniform(.24, .27), speed=speed, waypoints=[b, a]))
    return dict(id=f'{family}-{split}-{index:04d}', family=family, split=split,
                robot_start=[*start, bearing], robot_goal=goal, humans=humans, rectangles_m=rectangles)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--worker-sha', required=True)
    a = p.parse_args()
    profile = json.loads(a.base.read_text())
    if profile['status'] != 'illustrative':
        raise ValueError('Generated profiles are illustrative')
    profile.pop('human_dynamics', None)
    profile['gazebo'].update(obstacle_policy=True, sim_no_return_clear=True,
                             pedestrian_waypoint_dwell_s=14., worker_sha256=a.worker_sha)
    profile['reward'].update(progress=2.,time=.02,turn=.015,intervention=.02,
                             human_clearance=.15,wall_clearance=.10,human_margin=.15,wall_margin=.15)
    profile['mission_note'] = 'Waffle Pi mixed-obstacle bank with robot-frame LiDAR observations.'
    profile['scenario_bank'] = {'generator': Path(__file__).name, 'per_split': 500,
                                'families': FAMILIES, 'split_specific_clutter': True}
    profile['scene']['rectangles_m'] = []
    profile['scene']['scenarios'] = []
    for split, seed in (('train', 87630), ('validation', 31948), ('test', 66442)):
        rng = random.Random(seed)
        profile['scene']['scenarios'].extend(sample(rng, split, i) for i in range(500))
    with a.output.open('x') as stream:
        json.dump(profile, stream, separators=(',', ':'))
        stream.write('\n')


if __name__ == '__main__':
    main()
