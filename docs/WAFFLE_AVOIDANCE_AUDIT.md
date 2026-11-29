# Waffle Pi avoidance audit

Audited the active H100 source at `a860a61` with the revised refuge run launched
at `41c95a5`. The run is `crowdnav_refuge_control8_seed449_20261129T132109Z`.
At the review snapshot it was in its first stage, with 1,680 transitions
and no completed held-out evaluation. The training CSV reported a recent mean
reward of -27.51. This is an aggregate reward with no outcome breakdown, so
it cannot establish how many collisions occurred or which subsystem caused
them. The prior eight-case result is from the truth-assisted reference
controller, with eight reaches, no envelope violations/contact and 1.33%
gate intervention. Those are feasibility results on eight sampled cases.

## Findings ordered by impact

| Finding | Classification and effect |
|---|---|
| Static obstacle geometry never reaches the actor | Confirmed missing capability. The native observation is robot/goal state, velocity, and person positions/forecast features. No scan, obstacle tokens, map, local occupancy or free-space representation reaches the actor or critic. The ROS policy has the same omission. Different obstacles can therefore produce identical observations. A raw-scan gate can stop the robot but cannot provide a route around a box or wall. |
| Neither interior clutter nor difficult heading changes are covered | Confirmed evaluation gap. The active profile has 1,500 cases, zero interior rectangles, and initial goal bearing error below 3e-16 rad in every case. Three agents use peripheral paths and one crosses. An 18-second waypoint dwell creates a clearance window. Validation/test are independently sampled from the same geometry family. They do not test blocked goal lines, corners, narrow passages, static/moving combinations, or the paper's varied continuous flow. A policy can exploit heading and timing instead of using predictions. |
| Same all-direction gate can block harmless maneuvers | Confirmed behavior. A synthetic clear scan passes a 0.09 m/s forward command. Adding only one rear beam at 0.40 m makes the gate return zero for both speed and yaw. The recent simulator no-return change preserves this rule. It is conservative by design but can produce deadlocks near furniture and suppress attempts to turn out of a blocked corridor. The policy has no explicit gate state, obstacle bearing, or applied-command log for learning diagnosis. |
| Gate depends on the person detector in simulation | Confirmed contract mismatch. Sim guard requires valid detector/track state and freshness, as well as raw LiDAR coverage. The physical gate independently consumes raw scan, odometry and a requested twist. The physical policy separately handles detector/TF errors. Recovery and timestamps are different. An all-no-return simulated scan may meet the revised coverage semantics and still trigger a detector input fault. |
| One excess detection can wipe all tracks | Confirmed behavior. Tracker capacity equals four simulated humans. A fixture with five valid points sets overflow. In Gazebo overflow clears the full history, zeros visibility, resets the recurrent state and blocks commands. The ROS policy also treats overflow as a full fault. A false positive or temporarily unmatched track is enough. Runtime frequency on the revised run is unknown because causes are not logged. |
| Prediction penalty can favor ending the episode early | Confirmed objective counterexample, runtime effect unmeasured. Forecast shaping checks the current robot center against future human means and can apply -5 each step. One progress step at 0.10 m/s has a nominal maximum reward of 0.075. With gamma 0.99, seven steps at -5 followed by success +10 yield -24.65 even before other shaping, below immediate collision -20. This can punish holding a safe position when the predictor is wrong or the gate has already removed all feasible commands. No evidence that the current actor intentionally exploits it. |
| Prediction loss differs from the published equation | Confirmed discrepancy. Paper Eq. 2 halves the collision penalty at the first future step. The deployed wrapper starts at a denominator of four and uses a nominal human radius. It evaluates frozen means at the post-transition current robot position. The principle matches paper intrusion scoring, but the implementation is not a swept collision check between predicted future robot and pedestrian paths. Forecast uncertainty and hit confidence do not reach the policy. |
| Forecast availability is hidden and turn wrap can complicate transfer | Confirmed representation limits. A valid person without enough adjacent history receives repeated current relative positions in forecast slots, indistinguishable from a true stationary forecast. If there are zero detections, attention accepts one sentinel slot to avoid an empty mask. Robot coordinates and goals are absolute in the odom frame, heading is modulo 2 pi, and pedestrian offsets are translated but not rotated into the robot frame despite a comment saying robot frame. This permits dependence on spawn/odom origin and introduces a heading discontinuity at the wrap. Not shown to drive current failures. |
| Frozen detector/tracker/GST not qualified on this distribution | Evidence gap. Gazebo projects LiDAR detections through timestamped encoder odometry, associates them with a fixed constant-velocity Kalman tracker and fills 5 GST forecast steps from the trained model. Track misses and identity switches remove/replace history. The predictor is frozen and had no per-horizon forecast accuracy check on the revised bank. A 1.25-second forecast may be useful for yielding, but at 0.10 m/s the robot travels only 0.125 m during that span. Test tracking recall, swaps, forecast ADE/FDE and predicted crossing times against same-case truth. Evaluate current-position, constant-velocity, GST and oracle observations separately with matched rewards. |
| Static rectangle order is inconsistent | Reproduced bug. Scene validation and Gazebo expect `[xmin,ymin,xmax,ymax]`. The scheduled human goal sampler unpacks `[xmin,xmax,ymin,ymax]` and validates the wrong coordinate pairs. A canonical rectangle [0,1,2,3] admitted point [1.7,1.4], which lies inside. Current profile has neither rectangles nor scheduled random goals, so this cannot explain the present run. It must be corrected before adding clutter to the randomized regime. |
| Human ORCA has no obstacle route planner | Confirmed limitation. ORCA solves human velocity constraints, then a separate endpoint/segment clearance check rejects steps that run into wall or box geometry. It does not replan around the obstruction. When an allowed random goal lies behind a wall the person may stall, even after fixing the rectangle order. Qualify explicit routes and measure stalled pedestrians when adding static obstacles. |
| Native motor geometry is hard-coded despite profile calibration fields | Confirmed discrepancy. The profile validates wheel radii and track width. The native worker uses fixed 0.033 m radii and 0.287 m track for command conversion and encoder odometry. The active profile matches those nominal values, so no mismatch is shown for this run. Other measured radii/track would silently fail to affect the native conversion. The illustrative gains, noise and braking parameters do not establish a physical transfer claim. |
| Ablation controls can silently leave attention enabled | Reproduced bug. Historical `type=bool` CLI parsing turns the text False into True. The active self-attention actor uses its robot-human attention unconditionally, and does not read `use_hr_attn`. Current runs intend both attention blocks on, so this affects audit/ablation validity, not their intended configuration. Human-human freezing is a separate working mechanism. |
| Collision, physical contact and safety margins have distinct meanings | Confirmed metric limitation. Episode collision is a union of swept human disks, static envelope and worker contact/tilt. It can report a clearance violation without Gazebo contact, as seen on seven of eight cases before the waypoint pause. Contact flag also includes excessive tilt. Worker contact source IDs are discarded and 50 ms substep data are not in evaluation traces. Keep the composite criterion while reporting separate terminal signals and detailed first-failure evidence. |
| Rollout diagnostics cannot distinguish training failure modes | Confirmed observability gap. Runtime logs show average reward and PPO losses, not per-outcome samples, reward components, gate reasons, track/forecast validity, requested/authorized/measured commands or episode progress by scene family. The latest early-stage score cannot distinguish contact, envelope overlap, timeouts, spinning or over-penalized waiting. Repeated fixed validation is useful for trends but covers one pattern, and stopping thresholds do not include target requirements for path efficiency, minimum clearance or ITR. |

## Mechanics that checked out within this audit

- The forward-only native action maps actor latent speed/yaw to the capped
  command. PPO evaluates the stored latent action with its stored log
  probability. A deterministic downstream mapping does not require a
  tanh Jacobian for PPO's latent likelihood ratio. A many-to-one clamp and
  gate still reduce usable exploration. Training samples and evaluation uses
  the action mean. Their parity remains an empirical question.
- Recurrent resets and episode termination are tracked separately in the
  Gazebo rollout and GAE paths. Minibatches preserve temporal ordering
  within each sampled world. These checks do not prove sample efficiency.
- The launcher uses separate train, validation and locked test splits,
  verifies unique validation cases and offline trace parity, and qualifies
  the locked test only after sustained success/collision/gate thresholds.
  Those protections do not check that the cases require obstacle prediction.
- The active settings are 8 worlds, 30 recurrent steps, 8 minibatches,
  five PPO epochs, Adam 4e-5 and no entropy bonus. A single world per
  minibatch can be noisy. These are experimental choices. Change attention
  freezing, exploration and batch size separately after the capability
  and reward gaps are addressed.

## Paper and target robot

CrowdNav++ (Liu et al., arXiv:2203.01821, sections III to V) uses holonomic
simulation, immediate velocity commands up to 1 m/s, and up to 20 people.
It trains for 20 million timesteps. Its physical TurtleBot 2i study reported
wall collisions and identified environmental constraints as future work.
Its results do not validate stationary furniture avoidance. The original
SARL arXiv:1809.08835 is a separate crowd-navigation comparator. A Waffle Pi
adaptation should qualify static-only, dynamic-only and mixed environments,
and compare with a classical local-planning baseline using the same
estimated inputs. Preserve paper-style SR/NT/PL/ITR/SD in addition to
physical-contact, clearance, intervention, stalls and timeout metrics.

## Evidence to collect before claiming avoidance

1. For static obstacles, couple the human-aware actor to an explicit local
   planner with static geometry and local waypoints, or extend the actor
   and critic with an obstacle branch. Evaluate cases where routes around
   an obstacle are required. Keep an independent final safety gate.
2. On development scenarios, test a geometry-aware reference controller
   through the same gate. Compare it with an odometry-only goal follower to
   establish whether each dynamic case actually needs anticipation. Add
   heading variation, asynchronous crossing arrivals and mixed clutter
   after validating feasibility.
3. Trace actor commands, authorized commands, wheel motion, gate reasons,
   tracker resets and reward terms. Compare how reward ranks collision,
   waiting and successful detours. Recalibrate a measured physical profile
   and replay identical ROS data through the full input and command chain.
4. Hold back genuinely different scene families, not just seeded variations
   of the same path. Use separate validation for curriculum decisions and a
   final test that includes static-only, dynamic-only and mixed slices.

## Audit coverage

Inspected the active launcher and run logs, Gazebo world construction,
native drive and scan worker, vector environment and gate, scene generators,
geometry and human goal logic, detector/track/history and GST observation
and reward integration, attention/GRU and native action mapping, rollout
storage and PPO, evaluator/trace scoring, and the ROS policy/gate interface.
Ran read-only source probes for rectangle ordering, tracker overflow, rear
beam rejection, attention CLI parsing, reward ordering and scenario coverage.
No new training, simulation rollout, physical trial, or source fix was
made during this audit. Legacy alternate backends, external Gazebo/DR-SPAAM
source internals and all combinations of optional flags were not exhaustively
verified. No statement of zero remaining bugs follows from this audit.
