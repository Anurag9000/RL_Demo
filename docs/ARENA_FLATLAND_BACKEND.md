# Arena-Rosnav Flatland backend (TurtleBot3 Waffle Pi)

This checkout vendors the original `ignc-research/arena-rosnav` repository as a
Git submodule at `third_party/arena-rosnav`, on `noetic-devel`. The checked-in
submodule pointer is the upstream commit
`3b7a80c4bad4511406afb52443b856c510f6bc53`. It is an additional simulator
backend; the existing Gazebo worker and Gazebo training path remain available.

## Exact model and launch

Use the Arena model token `waffle_pi` (the model is the TurtleBot3 Waffle Pi).
The upstream model declares a 0.208 m circular footprint, 0.26 m/s maximum
linear speed, 1.82 rad/s maximum yaw speed, and 3.5 m 360 degree LiDAR. The
Flatland model uses differential drive and Box2D planar physics. These are the
upstream nominal model values, not measured calibration results for our robot.

Run this legacy ROS 1 simulator in its own Ubuntu 20.04 / ROS Noetic workspace
or container. Follow the pinned checkout's `docs/Installation.md` and
`setup.sh`/`setup2.sh` dependency instructions, including the additional source
repositories in `.rosinstall`; do not run those privileged setup scripts on the
host. Once the workspace is built and sourced, the headless launch is:

```bash
roslaunch arena_bringup start_arena_flatland.launch \
  model:=waffle_pi train_mode:=true show_viz:=false use_rviz:=false
```

The upstream launch sets a 0.01 s physics step, 10 Hz LiDAR, and a 10 Hz
action-frequency default. Its source comment recommends
`step_size * laser_update_rate == 1`. Keep the requested experiment interval
(including 0.5 s) at the policy/control layer by holding each action across
multiple simulator steps; do not set Box2D's physics step to 0.5 s. Any change
to action holding must be represented in the run manifest.

## SARL integration boundary

Arena's `FlatlandEnv` is a Gym environment that supplies laser/goal observations
and Arena reward/task semantics. Our `scripts/train_sarl_waffle.py` expects the
custom LM-SARL state assembled from odometry plus DR-SPAAM human tracks, our
existing reward/timeout behavior, and our ORCA scenario generator. Swapping
only the ROS launch command would therefore **not** preserve the current SARL
experiment. Keep the policy implementation, optimizer, and checkpoint format
unchanged when adding an Arena environment adapter; do not substitute Arena's
Stable-Baselines3 trainer or its bundled SARL-Star implementation.

The pinned upstream source and exact headless Waffle Pi launch are now part of
the repository. The custom SARL-to-Arena adapter still needs implementation
and a Noetic runtime smoke before `arena_flatland` can be selected by the SARL
trainer or used for training. Until then, SARL training continues to use the
explicit Gazebo backend. No training job was launched by this source
integration, and no speedup has been measured.

## Reproducibility

Clone/update the pinned source with:

```bash
git submodule update --init --recursive third_party/arena-rosnav
git -C third_party/arena-rosnav rev-parse HEAD
```

Arena-Rosnav is a legacy ROS 1 project; its upstream README says it is no longer
actively maintained. Treat this as a reproducible legacy backend, not a
maintained or performance-validated replacement.
