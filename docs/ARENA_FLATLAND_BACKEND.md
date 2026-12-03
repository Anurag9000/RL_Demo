# Arena-Rosnav Flatland backend (TurtleBot3 Waffle Pi)

This checkout vendors the original [`ignc-research/arena-rosnav`](https://github.com/ignc-research/arena-rosnav)
repository as a Git submodule at `third_party/arena-rosnav`, on `noetic-devel`.
The checked-in submodule pointer is upstream commit
`3b7a80c4bad4511406afb52443b856c510f6bc53`. Arena Flatland is now the default
backend for `scripts/train_sarl_waffle.py`; pass `--backend gazebo` to retain
the prior Gazebo path.

## Exact model and launch

Use the Arena model token `waffle_pi` (the model is the TurtleBot3 Waffle Pi).
The upstream model declares a 0.208 m circular footprint, 0.26 m/s maximum
linear speed, 1.82 rad/s maximum yaw speed, and 3.5 m 360 degree LiDAR. The
cross-product experiment caps the SARL action space at 0.20 m/s while retaining
the 0.26 m/s hardware capability as a separate bound. The Flatland model uses
differential drive and Box2D planar physics. These are upstream nominal values,
not measured calibration results for our robot.

Run this legacy ROS 1 simulator in its own Ubuntu 20.04 / ROS Noetic workspace
or container. Follow the pinned checkout's `docs/Installation.md` and
`setup.sh`/`setup2.sh` dependency instructions, including the additional source
repositories in `.rosinstall`; do not run those privileged setup scripts on the
host. Once the workspace is built and sourced, the headless launch is:

```bash
roslaunch arena_bringup start_arena_flatland.launch \
  model:=waffle_pi train_mode:=true show_viz:=false use_rviz:=false
```

The upstream launch sets a 0.01 s physics step and 10 Hz LiDAR; its source
comment recommends `step_size * laser_update_rate == 1`. The adapter sets
`robot_action_rate` from each run's policy interval. For the configured 0.5 s
interval, it holds each command while Flatland advances 50 physics substeps.
The run manifest records both intervals. Do not set Box2D's physics step to
0.5 s.

## SARL integration boundary

`sarl_waffle/arena_flatland_env.py` wraps Arena's Gym environment behind the
same reset/step/state contract used by the SARL `Explorer`. The value network,
SARL action enumeration, ORCA demonstration expert, replay format, optimizer,
and checkpoint schema are unchanged. The adapter maps Arena's measured odometry
and scan through DR-SPAAM and the existing Kalman tracker; LM-SARL sees only
robot pose/velocity, goal, and tracked people. It does not read Flatland world
truth. For the speed/timeout sweep, SARL actions and demonstrations are limited
to 0.20 m/s; yaw is limited to the model's 1.82 rad/s, with its 0.208 m
footprint. The model can physically represent up to 0.26 m/s, but that capability
is not exposed as a policy action in this sweep.

The Arena branch's preconfigured Waffle Pi has a 3.5 m, 360-degree LiDAR and
differential drive. That upstream model does not include a camera sensor; the
existing SARL policy also does not consume camera frames.

For each episode, the adapter uses the existing SARL crossing scenario
generator, resets Arena's robot pose/goal, and spawns five moving two-leg
Flatland pedestrians at the requested preferred speed. Their routes are
scripted yoyo paths driven by Arena's Tween2 plugin; they do not run the
original paper's interactive ORCA human policy. The SARL expert and policy
still receive only detector/tracker output. Arena's reward is used to identify
physical collision, success, and timeout; SARL's existing reward shaping is
retained.

Each training process starts its own headless `roslaunch` and selects an
ephemeral ROS master port, so independent sweep processes do not share ROS
world state. The simulator is CPU-based; detector/policy inference uses the
requested PyTorch device. No training jobs are launched by the integration.

## Isolated Noetic image

Build from the repository root on a machine with Podman or Docker:

```bash
podman build -f Containerfile.arena-noetic -t rl-demo-arena-noetic .
```

The image builds the pinned Arena checkout and its `.rosinstall` dependencies,
then installs Python 3.8-compatible SARL, DR-SPAAM, and CUDA-enabled PyTorch
dependencies. For an evaluation run, mount the run root at the same absolute
path inside the container, expose the selected GPU, and invoke:

```bash
podman run --rm --network host --ipc host --device nvidia.com/gpu=all \
  -v /path/to/waffle_runs/RL_Demo:/path/to/waffle_runs/RL_Demo:Z \
  rl-demo-arena-noetic python3 /opt/rl-demo/scripts/train_sarl_waffle.py \
  --backend arena_flatland --run-root /path/to/waffle_runs/RL_Demo \
  --output /path/to/waffle_runs/RL_Demo/experiments/arena_probe \
  --probe-steps 2 --device cuda:0 --human-speed 0.2 \
  --episode-limit 50 --time-step 0.5
```

The detector checkpoint is expected at
`<run-root>/models/dr_spaam/ckpt_jrdb_ann_dr_spaam_e20.pth`. Probe mode exercises
reset, scan detection, tracking, SARL inference, replay construction, and one
optimizer step; it does not count as a training run or save a policy.

On the H100 host, the pinned image built successfully and a 30-step sensor-in-loop
probe completed through SARL inference, replay construction, and optimizer update.
The initial two steps had no tracked people because the generated crossing actors
were still outside the scan/detector's effective range. In the longer probe, the
first person was detected at step 3; one to two people were tracked in later steps.
This shows the scan-to-tracker path can produce observations; it is not a detector
accuracy or policy-performance evaluation. Each scan contained 359 valid returns.
The Arena model has no camera sensor and this SARL policy consumes no camera
frames.

On hosts with NVIDIA Container Toolkit CDI configured, the command above can use
`--device nvidia.com/gpu=all`. The H100 host used for qualification does not
provide that CDI device name. On that host, GPU inference worked by passing the
NVIDIA device nodes and host driver library directly:

```bash
podman run --rm --network host --ipc host \
  --device /dev/nvidia0 --device /dev/nvidiactl \
  --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.610.43.02:/usr/local/lib/libcuda.so.1:ro \
  -e LD_LIBRARY_PATH=/usr/local/lib \
  -v "$RUN_ROOT:$RUN_ROOT" \
  localhost/rl-demo-arena-noetic:20261203 \
  python3 /opt/rl-demo/scripts/train_sarl_waffle.py \
  --run-root "$RUN_ROOT" --output "$RUN_ROOT/experiments/arena_probe" \
  --probe-steps 30 --device cuda:0 --human-speed 0.2 \
  --episode-limit 50 --time-step 0.5
```

The driver library filename is host-specific; inspect the host's NVIDIA driver
before reusing that command elsewhere. Probe mode is a smoke test, not training.
On the qualified H100, launch the configured 84-run sweep through the prepared
container with:

```bash
python3 scripts/launch_sarl_waffle_sweep.py \
  --run-root "$RUN_ROOT" --device cuda:0 \
  --container-image localhost/rl-demo-arena-noetic:20261203 \
  --gpu-passthrough direct
```

The launcher dry run confirms all 84 combinations and target paths across both
backends, three room areas, two human speeds and seven horizons. It does not
start processes; omitting `--dry-run` runs jobs sequentially and stops at the
first failure. The matrix remains `configured_not_launched` until that explicit
launch. Probe mode is a smoke test, not training.

## Reproducibility

Clone/update the pinned source with:

```bash
git submodule update --init --recursive third_party/arena-rosnav
git -C third_party/arena-rosnav rev-parse HEAD
```

Arena-Rosnav is a legacy ROS 1 project; its upstream README says it is no longer
actively maintained. Treat this as a pinned legacy backend. Any claimed speedup
requires a matched Gazebo/Flatland benchmark; none is implied by the integration.
