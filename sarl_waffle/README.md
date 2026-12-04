# Waffle SARL training

The source under `third_party/sarl` is the authors original SARL repository at
20d678085c06831e658a65b9e20c8bb6f6ecdc10, including its MIT license. The
Waffle adapter uses the original value network, replay builder and trainer;
observable pedestrian counts are handled by removing padded rows before the
original attention operation. For no detections, the crowd embedding is zero.
The full paper LM-SARL variant enables its occupancy map.

Paper and released code differ: the paper specifies Adam and 5000 episodes of
epsilon decay, while the released trainer uses SGD with momentum and its
configuration specifies 4000. The Waffle launcher uses the paper values.
The extra in-place rotations, bounded differential drive, tracked observation
input, constant-velocity one-step prediction, motor and safety gate, and
120-second limit are adaptations to the Waffle Pi. The paper uses holonomic
commands, simulator lookahead, ground-truth coordinates and a 25-second limit.
The training and held-out scenario banks retain the five-person paper
circle-crossing cases and add one deterministic static-block case in every
four. Rectangles are spawned as collidable Gazebo boxes and Arena Flatland
polygons. SARL receives scan-derived stationary obstacle proxies in addition
to detected-person tracks; the policy receives no simulator map or rectangle
truth. This is a bounded static-block navigation task, not a general map
planner. Live obstacle recovery and trained-policy performance still require
simulator qualification. The source profile is illustrative and is not an
empirical calibration of a specific physical robot.

The server runtime requires Gym 0.26.2 and Python-RVO2 (commit
c2c46ba8d59556aa10faf03479293236efea154d), plus the existing Waffle Gazebo,
DR-SPAAM and PyTorch dependencies. Python-RVO2 can be built using Cython in an
isolated dependency directory. The runtime paths and simulator assets are
provided explicitly by the launcher environment. Keep the original SARL path
before the main repository on Python import lookup because both projects use
the package names `crowd_nav` and `crowd_sim`.
