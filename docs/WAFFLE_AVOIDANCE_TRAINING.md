# Waffle Pi obstacle avoidance training

The avoidance profile uses native Waffle Pi Gazebo dynamics, encoder odometry,
real simulated LiDAR, and DR-SPAAM detections. The policy receives 36
body-frame range sectors and a scan coverage bit. The actor and critic consume
robot-frame goal, velocity and pedestrian features. GST runs in the odometry
frame and supplies a separate forecast-validity feature. The pretrained
CrowdNav attention and recurrent weights initialize the learner. The new
observation projections start at zero, and the native action head and Adam
optimizer start fresh. GST remains frozen.

The directional safety gate uses raw LiDAR and the requested and measured
motion envelopes. It can suppress translation while authorizing rotation.
Stale or dangerously close measurements still stop the robot. Gazebo
guard data and person-observation faults have separate checks. Existing ROS
output permissions still apply. Arming the directional ROS gate requires
dedicated supervised stopping evidence and measured LiDAR extrinsics.

The profile has static-only, moving-only and mixed episodes with
split-specific clutter, turns at spawn, and explicit pedestrian paths.
Scheduled random goals reject segments through static geometry. Training
uses bounded route-distance reduction, actual clearance and outcomes.
A stationary step receives zero progress reward, including on timeout. Static geometry used for reward never enters the observations.
Predicted personal-zone overlap no longer incurs additive collision-like
penalties. The reference controller uses privileged route and pedestrian
states to check scene feasibility. It is separate from the learned policy.

Completed episodes record outcomes, contacts and tilt, envelope violations,
minima, reward terms, tracker overflow counts, and a 50 ms trace of
requested, authorized and measured motion. Evaluation balances scene
families and independently recomputes paper social metrics from saved
truth traces. Forecast summaries use position-matched tracks and compare
GST, a constant-velocity extrapolation and persistence on jointly valid
examples. Counts include all truth samples and matched tracks. They do not
correct for the detector's range or occlusion. Each avoidance evaluation
also reports success, collisions, clearance, ITR and straight-line SPL by
family. The driver requires sustained aggregate and per-family thresholds
before evaluating the separate test split.

Use the pinned `avoidance-v1` Gazebo image and worker with
`mission/profiles/waffle_gazebo_avoidance_500x3.json`. The profile generator
accepts the rebuilt worker's SHA-256. Use
`scripts/train_waffle_until_validated.py --profile ... --forecast-mode ...`
with `gst`, `persistence`, or `constant_velocity` for matched training
ablations. The default GST checkpoint has a five-step, 1.25-second horizon.
ROS shadow inference uses the checkpoint's recorded input contract.

The scenario geometry and drive settings are illustrative. Qualification
in Gazebo does not establish safety or performance on a physical robot.
