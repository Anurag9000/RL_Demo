# CrowdNav upstream comparison

Review snapshot: H100 checkout 313c5f2. The authors' CrowdNav++ repository
was cloned at 390773137be04ed14e27620dc5fd7c5e1a5b1f62. The authors'
SARL repository was cloned at 20d678085c06831e658a65b9e20c8bb6f6ecdc10.
The deployed 41665.pt is listed by the CrowdNav++ authors as the randomized
GST policy. It is not the SARL policy from arXiv:1809.08835.

## Transfer differences that need controlled experiments

1. The pretrained actor receives world-frame robot position, world-frame
goal, world-frame velocity, absolute heading and world-axis human offsets.
The Waffle obstacle-policy branch changes these features to body coordinates
before the same pretrained layers, zeros robot position and heading, adds a
LiDAR projection and masks the dummy-human attention result. The changed
representation is an actual distribution and computation shift. It may
damage useful pretrained representations, but the magnitude and its causal
effect on goal reaching are not measured. Compare the same pretrained
network on identical physically transformed scenes under both encodings before
deciding how to transfer it.
2. Original holonomic policy outputs continuous x/y velocities bounded at
1 m/s. The Waffle head is reinitialized for a forward-only tanh/clamp plus yaw
command, capped at 0.10 m/s and 0.50 rad/s and filtered by a LiDAR gate. A
negative speed latent maps to zero speed, so many different samples result in
the same action. A fresh action head must learn steering from sparse progress
in a much slower nonholonomic system. That is a transfer hypothesis supported
by the prior blocked-action traces, not a proved single cause.
3. Original and saved 41665 arguments set 16 worlds, 30 steps, five epochs,
two minibatches, and Adam 4e-5. The current 16-world run uses 16 minibatches,
one 30-step world each. That is 80 optimizer minibatch steps per rollout,
versus 10 in the released default, with eightfold smaller recurrent batches.
It can increase gradient noise and policy drift. Approximate KL, learning
curves and time to equal validation quality should determine whether that
matters. The paper says 30 steps of six episodes, which does not numerically
match the released default's eight worlds per minibatch.
4. The original uses 20 humans, 5 m sensing, 50 s episodes, 12 m square
arena, fast holonomic velocity, and randomized ORCA goal changes. Waffle uses
four humans, 3 m detector range, 90 s, a 5 m square and a structured bank
with static-only, dynamic and mixed cases. In the active bank people dwell
14 s at waypoints. Many differences adapt the robot and experiment, but
make the upstream performance figures nontransferable.
5. The paper's objective includes a penalty for overlap with forecast human
positions. The released GST wrapper implements the first forecast weight as
-20/4, followed by -20/8 etc. The paper equation starts at -20/2. The Waffle
obstacle-policy branch currently sets this forecast penalty to zero. GST
forecasts still enter observations, but the training objective no longer
contains the paper's forecast intrusion term. The previous -5 per-step
penalty could outweigh success after repeated waits. A direct restoration is
therefore an unvalidated experiment and should be compared with measured
forecast quality and terminal-reward ranking.
6. 30 steps represent 7.5 seconds at 0.25 s. At the Waffle speed cap, the
robot can travel at most 0.75 m over this span before dynamics or gate
intervention. Going around clutter may require turning and then moving over
multiple rollout windows. This is not an invalid GAE implementation, but
it puts more reliance on an accurate bootstrapped critic.
7. The original robot ignores humans outside sensor range, uses simulated
coordinates and stable identity slots. Waffle obtains legs through DR-SPAAM,
association, and timestamped odometry before GST. Detector recall, false
positives, association and forecast horizon accuracy affect the whole chain.
The saved evaluation metrics permit comparing matched GST, constant-velocity
and persistence forecast errors; paired forecast errors alone do not establish
that the actor uses the forecast.

## Mechanisms reviewed

Traced original configuration and checkpoint-saved arguments, simulator
reset/step/reward and human-goal logic, current and predicted observations,
GST wrapper and masking, attention and GRU, action distribution, recurrent
rollout storage, PPO and training initialization. Compared active Waffle
observation transforms, action mapping, geometry, gate, reward, rollout
and validation. Read the SARL value network, action enumeration and training
configuration for identity and methodology comparison. The original SARL
uses value-based action selection and imitation learning before reinforcement
learning, whereas the 41665 actor is CrowdNav++ PPO.

Coverage is limited to the relevant execution paths listed above. The full
103 Python files in the upstream CrowdNav++ tree, all GST training internals,
all 31 SARL Python files and external simulation dependencies were not
individually audited. No controlled training ablation or new physical
experiment was performed for this comparison. The active route-fix run
continues independently.
