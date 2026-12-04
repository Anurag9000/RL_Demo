# CrowdNav Policy Robot — Cumulative Issue Ledger

**Revision:** 2026-12-04 • 117 received MP4 attachments / 91 non-identical video files / 251 episode depictions (246 after removing five previously verified repeat depictions; additional replay overlap unresolved) • 26 issue or validation categories.

**Scope and limitations:** Cumulative review of 59 accessible MP4 attachments, including seven byte-identical reuploads. The 40 earlier videos were inspected using first, midpoint and terminal frames (V01 additionally split into five episodes). The 12 new non-identical files V41–V52 were inspected at nine evenly spaced timestamps including endpoints, with cumulative trace overlays. All five standalone SARL clips reproduce the five episodes of V01; three corresponding plot-region frames per episode were pixel-identical. They are retained for evidence resolution, not counted as independent trials. No full-frame quantitative audit or continuous-motion certification is claimed. The supplied concat text file lists these five standalone clips and is not a video. The first three batches accounted for 59 video attachments. The fourth batch adds 19 five-episode files (95 episode depictions). All fourth-batch frames were decoded to identify episode boundaries; first, midpoint and final rendered frames of each episode were compared, and terminal cumulative trajectory traces inspected. Full-frame behavioral measurement is not claimed. The latest five-episode suites can overlap prior single-episode recordings; do not count these depictions as independent experiments. All clips show post-run simulator truth rather than camera feeds. Filename metadata is not independently verified.

**Fifth batch:** V72–V91: 20 five-episode videos, 100 episode depictions; 52 Collision, 16 Timeout, 32 ReachGoal. All episode titles and terminal labels inspected, all frames decoded for boundary detection, first/midpoint/terminal plots and terminal cumulative trajectories reviewed. Partial automated center-tracking completed for V72–V85; no full-frame quantitative certification.

**Latest sixth batch:** 19/19 reuploads are byte-identical to V73–V91; no new distinct video or episode depiction. SHA-256 audit and supplementary trajectory tracking for V86–V91 are documented in Section 9.

## 1. Outcome inventory

| Renderer outcome | First 151 depictions | Fifth batch (100) | Cumulative depictions | After five verified repeat depictions removed* |
|---|---:|---:|---:|---:|
| Collision | 109 | 52 | 161 | 161 |
| Timeout | 33 | 16 | 49 | 44 |
| ReachGoal | 9 | 32 | 41 | 41 |
| Total | 151 | 100 | 251 | 246 |

*Rendered episode depictions, not independent trials. Seven byte-identical reuploads excluded; additional overlap between single and five-episode videos, repeated layouts and possibly identical episodes remains unresolved. Earlier 95-depiction batch: 82 Collision, 13 Timeout, 0 ReachGoal. Latest batch: 52 Collision, 16 Timeout, 32 ReachGoal. Do not interpret these as independent performance estimates. Severity refers to simulated consequences.

## 2. Consolidated issue register

| ID | Issue | Severity | Observable evidence | Video IDs | Recommended diagnostic / regression test | Status |
|---|---|---|---|---|---|---|
| I01 | Goal noncompletion / timeout | High | Goal not reached by termination; 90 s cases and all five 119.2 s LM-SARL episodes. | V01, V02, V03, V04, V05, V12, V20, V21, V22, V23, V24, V42, V43, V44, V45, V46 | Report success/collision/timeout separately; quantify residual goal error; rerun identical cases with time-to-goal and progress logs. | Open |
| I02 | Prolonged translation stall | High | Midpoint and terminal robot centers nearly identical despite ample time; may be intermittent movement between samples. | V01, V02, V03, V04, V12, V22, V23, V24, V42, V45, V46, V51, V52 | Measure rolling progress, zero-command fraction, odometry vs cmd_vel and recovery behavior. | Open |
| I03 | Static-obstacle corner trapping | High | Robot approaches upper-left corner of central rectangular obstacle but fails to bypass it. No visible impact required for failure. | V02, V03, V23 | Log occupancy, footprint inflation, route/subgoal, action masks and obstacle clearance; test both sides of block. | Open |
| I04 | Lateral escape / boundary trapping | High | Robot travels left toward plot boundary instead of progressing south to goal; stalls there. Plot edge is not proven physical wall. | V04, V22 | Check goal-vector frame, boundary constraints, waypoint sequencing and heading control. | Open |
| I05 | Looping and repeated path crossing | High | Curved/closed traces near start or above obstacle consume horizon without meaningful goal approach. | V05, V21 | Measure path efficiency, loop recurrence, cumulative yaw, action reversals; inspect local-minimum recovery. | Open |
| I06 | Heading change without effective translation | Medium–High | Heading differs between samples while center changes little; direct evidence of heading variation, not proof of continuous spinning. | V02, V03, V04, V12, V21, V22, V23, V24, V42, V44, V45, V46, V48, V51, V52 | Compare angular and linear command histories, heading error, rate limits and control saturation. | Open |
| I07 | Goal-direction deviation | Medium–High | Route deviates left/right or loops away from direct progress; includes LM-SARL episode 2 and large-loop run. Not every detour is undesirable. | V01, V05, V20, V21, V43, V48 | Check goal-frame transform, route conditioning, reward terms, progress and path efficiency. | Open |
| I08 | Very low effective goal progress | Medium–High | Long duration relative to distance traversed, including successful easy routes. Low effective speed is observed; cause may be intentional speed cap. | V01, V15, V20, V27, V28, V29, V30, V33, V34, V35, V36, V37, V42, V43, V44, V45, V46, V47, V48, V49, V50 | Measure desired/actual speed and distance, step duration, action scaling, stops, time-to-goal vs configured speed limit. | Open |
| I09 | Robot–pedestrian collision | Critical | Renderer explicitly labels Collision; human disc meets robot footprint near termination. Actor identity inferred visually where possible. | V06, V07, V08, V09, V10, V11, V13, V14, V15, V16, V17, V18, V19, V25, V26, V28, V31, V32, V38, V39, V40, V41, V47, V48, V50, V51, V52 | Use simulator contact and terminal reason logs to identify entity and true collision time; reject unsafe checkpoints. | Open |
| I10 | Early collision at near-stationary spawn | Critical | Robot translates very little while people converge in 0.8–1.8 s. | V06, V07, V08, V09, V10, V11, V13, V14, V16, V17, V18, V19, V25, V26, V31, V32, V38, V39, V40, V41 | Audit spawn clearance, time-to-collision, observation delivery, initialization delay, policy first action, command publication and moving-human response. | Open |
| I11 | Insufficient dynamic avoidance / clearance | Critical | Robot remains in predicted crossing region until contact; no successful evasive displacement visible. Cannot establish whether policy or downstream controller is responsible. | V06, V07, V08, V09, V10, V11, V13, V14, V15, V16, V17, V18, V19, V25, V26, V28, V31, V32, V38, V39, V40, V41, V47, V48, V50, V51, V52 | Record relative velocity, TTC, predicted trajectories, feasible action set and actual tracking; test braking vs escape under incoming agents. | Open |
| I12 | Repeated failure geometry across nominal variants | High | Identical or near-identical visible setups/outcomes across changed seed, GPU, scan, filtering, transfer, batch and recovery labels; V02/V23 also look similar. This is not proof of a wiring bug. | V06, V07, V08, V09, V10, V11, V13, V14, V16, V17, V18, V19, V23, V25, V26, V31, V32, V38, V39, V40, V41, V51, V52 | Compare scenario IDs, seed propagation, checkpoint hashes, active configs, trajectory hashes, raw observation/action logs; distinguish shared deterministic test cases from incorrect configuration. | Open |
| I13 | Timeout unresolved by longer horizon | High | Long-horizon recordings still fail. Especially LM-SARL five episodes and 90 s runs; not a controlled horizon-only comparison. | V01, V02, V03, V04, V05, V12, V20, V21, V22, V23, V24, V42, V43, V44, V45, V46 | Replay same initial conditions at multiple horizons and compare early progress; fix progress/escape before simply extending timeout. | Open |
| I14 | Multi-agent convergence / goal vicinity contention | High | Multiple pedestrians converge near the robot or approach goal corridor; robot fails to negotiate available moving gaps. | V10, V11, V15, V28, V47, V50 | Measure gap feasibility, nearest-neighbor selection, multi-agent interaction, goal occupancy, and deadlock handling. | Open |
| I15 | Stall in apparently unobstructed route | High | V12 stalls about halfway to goal; V42, V45 and V46 remain close to spawn after pedestrians settle away from the direct corridor. | V12, V42, V45, V46 | Check action outputs, waypoint goal distance, arrival tolerance, command/odometry, safety gating and map constraints. | Open |
| I16 | Pedestrian route reversals / angular trajectory segments | Review | Some people turn around or follow angular traces. May be prescribed route behavior rather than a defect; affects test realism and predictability. | V15, V27, V28, V29, V30, V33, V34, V35, V36, V37, V47, V48, V49, V50, V51, V52 | Audit pedestrian trajectory controller and acceleration limits; verify whether reversals are intended; diversify crowd schedules. | Open |
| I17 | 25 s run: horizon vs progress ambiguity | High | V20 ends at 24.2 s with minimal displacement over ~8 m route; filename suggests horizon too short but footage also shows low progress. | V20 | Test same episode at longer horizon, compare progress against nominal robot speed, inspect policy/control commands. | Open |
| I18 | Stall near stationary pedestrian after partial bypass | High | V24 initially bypasses central block toward left, then remains near person 1 rather than continuing to goal. | V24 | Test clearance, alternative path, goal-directed recovery and stationary-human avoidance. | Open |
| I19 | Successful easy-route evidence does not establish robust navigation | Review | Nine ReachGoal videos have ~1 m initial goal separation and relatively straight paths. Successful cases are not failures, but they do not resolve collision or long-route cases. | V27, V29, V30, V33, V34, V35, V36, V37, V49 | Separate easy vs adversarial scenario metrics; include longer routes, crossings, occlusions and randomization. | Open |
| I20 | Near-goal overshoot / lateral drift followed by collision | High | V28 curves past goal latitude and ends in contact with person 1 without reaching target. | V28, V47, V50 | Inspect target bearing, arrival radius, goal occupancy and terminal conditions; test near-goal controller and avoidance priority. | Open |

| I21 | Prolonged stationary exposure to recurring crowd traffic | Critical | V51/V52 robot remains at spawn for ~12.2 s while pedestrians traverse, turn and return; eventual contact with person 3. Distinct from immediate spawn collisions (I10). | V51, V52 | Compare per-step action, command acceptance and odometry; test whether the policy recognizes safe travel windows and initiates motion; verify collision risk during stationary waiting and escape feasibility. | Open |
| I22 | Apparent reward-variant degradation in paired scenarios | High | Seed431 rewardv4 collides at 13.0 s with little progress versus retry at 29.7 s near goal; seed432 rewardv4 collides at 77.0 s versus retry reaches goal at 16.2 s. Initial plotted geometry matches within each pair; configuration, checkpoint and human trajectories have not been controlled independently. | V47, V48, V49, V50 | Reproduce paired evaluations under identical seed, checkpoint initialization, human motion and horizon; log reward components, action distribution, speed, progress and minimum clearance. Do not conclude reward causation from filename alone. | Open |

| I23 | Failure to reacquire goal after passing obstacle side | High | Robot travels around the side of a rectangle or well outside its direct path, but does not turn back toward the goal; may continue toward boundary or loop on the far side. Distinct from being trapped at the initial corner (I03). | V53 E2/E4, V54 E2/E4/E5, V55 E2/E4, V56 E4 | Log goal-relative heading, route waypoint transition, goal bearing after obstacle clearance and progress along route; compare actual robot footprint clearance and route feasibility. | Open |
| I24 | Pedestrian occupation of goal region / approach corridor | High | A pedestrian disc covers or closely approaches the goal marker in multiple episodes; collision occurs elsewhere or robot does not complete. Occupation alone is not a policy fault; test whether policy waits safely, reroutes or recovers as target frees. | V53–V56 E2 (person 1 near goal); V57–V60, V63–V64, V66–V71 E4/E5; V61–V62 E2/E3/E5 | Measure goal occupancy duration, safe arrival feasibility, alternative approach directions, waiting clearance and collision priority; separate infeasible arrival windows from controller failures. | Open |
| I25 | Repetitive small-radius motion with negligible net progress | High | V72 E1–E5: all five 90 s runs remain close to spawn with repeated small loops, even with clear space; sampled rendered-center path is much greater than displacement. Unlike a large detour, motion is confined to a small region. | V72 E1–E5 | Plot cmd_vel, policy actions, angular velocity, goal heading error and rolling progress; compare deterministic action cycling, controller saturation and local recovery; reject stationary circling. | Open |
| I26 | Flatland teacher forecast mismatch at scripted pedestrian reversals | High | H100 S97 paired study: 2 s constant-velocity human forecasts had greater future-position error than 0.5 s forecasts in all six room/speed cells; retained turn-window 2 s errors were 0.178–0.883 m. Teacher labels differed on 23.6–58.9% of observed states. | H100 S97 paired Flatland study | Add a track-history/turn-aware forecast for non-reciprocal Tween2 actors; compare labels and controlled rollouts against both current horizons, then validate trained SARL without changing people, robot, room, speed, or episode constraints. | Open |

## 3. Per-video evidence ledger

Timestamps below are approximate displayed simulation times; container duration is playback duration. For short collision clips the final rendered time may be one frame earlier than the reported episode duration. Distances are approximate from plot axes.

| Video ID | Exact filename | Playback duration | Reported outcome | Linked issues | Observations / timestamp evidence |
|---|---|---:|---|---|---|
| V01 | `LM_SARL_episode2000_five_episodes.mp4` | 596.33 s | Timeout ×5 | I01, I02, I07, I08, I13 | Five episodes, each 119.2 s. E1 end: short leftward advance from (0,−4), still near start. E2: large leftward, curved deviation; ends near (−2.1,−1.1). E3: nearly vertical but incomplete advance, ends near (0,0.6), still ~3.4 m from goal. E4: short leftward hook and almost no forward progress. E5: short rightward advance, still near start. All five end well short of goal (0,4). |
| V02 | `avoidance_routefix_smoke_20261129T184706Z.mp4` | 90.07 s | Timeout | I01, I02, I03, I06, I13 | 0–45 s: moves toward upper-left corner of central rectangular obstacle; 45–90 s: essentially same center with changed heading, no bypass. Goal remains beyond obstacle. |
| V03 | `avoidance_smoke_20261129T134012Z.mp4` | 90.07 s | Timeout | I01, I02, I03, I06, I13 | 0–45 s: advances toward upper-left obstacle corner; 45–90 s: negligible positional change, heading changes from up-left to right. No route around obstacle. |
| V04 | `crowdnav_avoidance_candidate16_seed451_20261129T134938Z.mp4` | 90.07 s | Timeout | I01, I02, I04, I06, I13 | 0–45 s: bends left away from goal to near left plot boundary; 45–90 s: almost no translation, heading changes west to north. Ends far left and above goal. |
| V05 | `crowdnav_routefix_candidate16_seed452_20261129T185104Z.mp4` | 90.07 s | Timeout | I01, I05, I07, I13 | 0–45 s: curved loop above obstacle, returns toward start latitude; 45–90 s: additional crossing/looping path to right, remains above obstacle. No completion despite free space. |
| V06 | `crowdnav_validation_driver_smoke_20261129T071031Z.mp4` | 1.27 s | Collision | I09, I10, I11, I12 | 0–1.2 s: robot remains essentially at spawn; person 4 approaches from lower-right, person 3 approaches upper-left; terminal person 4 touches/overlaps robot footprint; tight two-sided squeeze. |
| V07 | `crowdnav_waffle_randomized_fixed_smoke_20261129T063758Z.mp4` | 1.27 s | Collision | I09, I10, I11, I12 | Same visible approach geometry as V06; no effective robot translation before terminal contact with person 4 at 1.2 s. |
| V08 | `crowdnav_waffle_reaudit_smoke_20261129T064854Z.mp4` | 1.27 s | Collision | I09, I10, I11, I12 | Same visible contact configuration as V06 at 1.2 s; re-audit variant does not visibly resolve failure. |
| V09 | `crowdnav_waffle_scan_values_smoke_20261129T065106Z.mp4` | 1.27 s | Collision | I09, I10, I11, I12 | Same stationary robot and person 4 convergence at 1.2 s as V06; scan-values variant does not visibly resolve failure. |
| V10 | `paper_nonrandomized_corrected_smoke_seed442_20261128.mp4` | 1.80 s | Collision | I09, I10, I11, I12, I14 | 0–1.7/1.8 s: negligible robot translation, person 2 approaches from below/right; person 4 converges from upper-left, terminal clearance collapses on both sides. Person 2 appears to touch/overlap footprint; contact actor needs log confirmation. |
| V11 | `paper_nonrandomized_gpu1_seed446_corrected_20261128.mp4` | 1.80 s | Collision | I09, I10, I11, I12, I14 | Same close-convergence geometry as V10, terminal ~1.7–1.8 s; heading differs slightly but no material escape. Person 2 appears nearest lower-right. |
| V12 | `paper_nonrandomized_route_smoke_v2_seed444_20261128.mp4` | 90.07 s | Timeout | I01, I02, I06, I13, I15 | 0–45 s: moves ~1 m toward goal with slight upward bend; 45–90 s: center effectively unchanged in open corridor, with stationary people far from path. No obstacle in direct remaining route. |
| V13 | `paper_randomized_corrected_smoke_seed441_20261128.mp4` | 1.27 s | Collision | I09, I10, I11, I12 | At 1.2 s person 4 meets robot from lower-right; person 3 approaches from upper-left. Same failure geometry as V06. |
| V14 | `paper_randomized_gpu0_seed445_corrected_20261128.mp4` | 1.27 s | Collision | I09, I10, I11, I12 | At 1.2 s person 4 meets near-stationary robot; nearly identical trace to V13 despite different seed/GPU label. |
| V15 | `paper_randomized_schedule_smoke_v3_seed443_20261128.mp4` | 20.53 s | Collision | I08, I09, I11, I14, I16 | 0–10.3 s: very slow progress toward goal while crowd crosses. 10.3–20.5 s: robot drifts upward/right and stops short of target; person 2 arrives from above, terminal footprints meet/overlap at ~20.5 s. Person 2 trace has angular direction changes. |
| V16 | `policy_only_gst_identity_transfer_20261202a.mp4` | 1.27 s | Collision | I09, I10, I11, I12 | At 1.2 s near-stationary robot is reached by person 4, person 3 close on other side. Same geometry as V06. |
| V17 | `policy_only_map_filtered_smoke_20261202a.mp4` | 1.27 s | Collision | I09, I10, I11, I12 | At 1.2 s person 4 reaches robot; map-filtered variant does not visibly alter outcome. |
| V18 | `policy_only_mixed_slow_smoke_20261202a.mp4` | 1.27 s | Collision | I09, I10, I11, I12 | At 1.2 s person 4 reaches robot; mixed-slow label does not visibly alter outcome. |
| V19 | `policy_only_native_transfer_smoke_20261202a.mp4` | 1.27 s | Collision | I09, I10, I11, I12 | At 1.2 s person 4 reaches robot; native transfer variant does not visibly alter outcome. |
| V20 | `sarl_25s_horizon_too_short.mp4` | 24.27 s | Timeout | I01, I07, I08, I13, I17 | 24.2 s terminal label. Starts at (0,−4); ~12.1 s barely advanced, then slight leftward drift; end near (−0.3,−3.3), still ~7 m from goal. Horizon label alone does not explain low progress. |
| V21 | `waffle_init_pretrained_seed453_20261129T194650Z.mp4` | 90.07 s | Timeout | I01, I05, I06, I07, I13 | 0–45 s small loop near initial position; 45–90 s returns close to start with small leftward net drift. No meaningful approach to obstacle or goal. |
| V22 | `waffle_init_pretrained_smoke_20261129T194301Z.mp4` | 90.07 s | Timeout | I01, I02, I04, I06, I13 | 0–45 s moves left toward plot boundary, parallel to upper side of obstacle; 45–90 s remains there with different heading; no southward bypass. |
| V23 | `waffle_init_scratch_seed453_20261129T194650Z.mp4` | 90.07 s | Timeout | I01, I02, I03, I06, I12, I13 | 0–45 s reaches same obstacle corner as V02; 45–90 s stationary center and heading change. Visually near-identical trajectory to routefix smoke V02. |
| V24 | `waffle_init_scratch_smoke_20261129T194301Z.mp4` | 90.07 s | Timeout | I01, I02, I06, I13, I18 | 0–45 s moves diagonally down-left around obstacle toward person 1; 45–90 s remains close to stationary person 1 and far left of goal. Bypass starts but does not finish. |
| V25 | `waffle_pretrained_transfer_seed438_rand41665_v5_250k_20261127.mp4` | 0.80 s | Collision | I09, I10, I11, I12 | 0–0.8 s: near-stationary robot; person 1 converges from right, terminal orange and blue discs overlap/touch. Goal to left remains unreached. |
| V26 | `waffle_pretrained_transfer_smoke_seed438_rand41665_20261127.mp4` | 0.80 s | Collision | I09, I10, I11, I12 | Same immediate person 1 collision at ~0.8 s as V25. |
| V27 | `waffle_safe_clearance_gpu0_ppo_10k_seed427_20261127.mp4` | 16.53 s | ReachGoal | I08, I16, I19 | 16.5 s reach for approximately 1 m initial separation; nearly straight path; pedestrian traces show turnarounds, with no major avoidance maneuver visible. Slow completion; no collision label. |
| V28 | `waffle_safe_clearance_gpu0_ppo_10k_seed429_20261127.mp4` | 29.80 s | Collision | I08, I09, I11, I14, I16, I20 | 0–14.9 s slow movement; 14.9–29.8 s arcs upward past goal latitude, person 1 converges from above/right; final blue/orange contact near goal. Goal remains unreached despite initial ~1 m separation. |
| V29 | `waffle_safe_clearance_gpu0_ppo_10k_seed431_20261127.mp4` | 19.53 s | ReachGoal | I08, I16, I19 | 19.5 s for ~1 m initial separation; slight upward bend near goal, slow net progress. People turn at ends of routes. No collision label. |
| V30 | `waffle_safe_clearance_gpu0_ppo_10k_seed433_v3rep_20261127.mp4` | 15.53 s | ReachGoal | I08, I16, I19 | 15.5 s for ~1 m initial separation, slight upward offset, near-straight approach; pedestrian turnarounds. No collision label. |
| V31 | `waffle_safe_clearance_gpu0_ppo_seed437_v5_250k_b8_20261127.mp4` | 0.80 s | Collision | I09, I10, I11, I12 | ~0.8 s person 1 reaches near-stationary robot from right. Same configuration as V25. |
| V32 | `waffle_safe_clearance_gpu0_ppo_seed437_v5_recovery1_20261127.mp4` | 0.80 s | Collision | I09, I10, I11, I12 | ~0.8 s person 1 reaches robot from right, recovery variant still fails. |
| V33 | `waffle_safe_clearance_gpu1_ppo_10k_seed428_20261127.mp4` | 13.53 s | ReachGoal | I08, I16, I19 | 13.5 s for ~1 m initial separation, nearly straight route; pedestrian reversals, no collision label. |
| V34 | `waffle_safe_clearance_gpu1_ppo_10k_seed430_20261127.mp4` | 15.07 s | ReachGoal | I08, I16, I19 | 15.0 s for ~1 m initial separation; small upward offset; pedestrian reversals, no collision label. |
| V35 | `waffle_safe_clearance_gpu1_ppo_10k_seed432_20261127.mp4` | 18.53 s | ReachGoal | I08, I16, I19 | 18.5 s for ~1 m initial separation; slow near-straight route, no collision label. |
| V36 | `waffle_safe_clearance_gpu1_ppo_10k_seed434_v3rep_20261127.mp4` | 15.53 s | ReachGoal | I08, I16, I19 | 15.5 s for ~1 m initial separation; path and scenario visually similar to V30, no collision label. |
| V37 | `waffle_safe_clearance_gpu1_ppo_10k_seed435_v3rep_25k_20261127.mp4` | 19.80 s | ReachGoal | I08, I16, I19 | 19.7–19.8 s for ~1 m initial separation; near-straight path with small offset; no collision label. |
| V38 | `waffle_safe_clearance_gpu1_ppo_250k_seed436_v5_20261127.mp4` | 0.80 s | Collision | I09, I10, I11, I12 | ~0.8 s person 1 approaches from right and makes contact; stationary robot, goal left. |
| V39 | `waffle_safe_clearance_gpu1_ppo_seed436_v5_250k_b16_20261127.mp4` | 0.80 s | Collision | I09, I10, I11, I12 | ~0.8 s person 1 contact; batch-16 label does not visibly improve failure. |
| V40 | `waffle_safe_clearance_gpu1_ppo_seed436_v5_recovery1_20261127.mp4` | 0.80 s | Collision | I09, I10, I11, I12 | ~0.8 s person 1 contact; recovery variant retains same failure geometry. |

| V41 | `policy_only_visible_reward_transfer_20261202a.mp4` | 1.27 s | Collision | I09, I10, I11, I12 | 0–1.2 s: almost no robot displacement. Person 3 converges from left/upper-left and person 4 from lower-right; at 1.2 s person 4 meets robot footprint, with person 3 also close. Visible-reward transfer does not resolve the same short collision geometry as V16–V19. |
| V42 | `sarl_episode_01_seed20261202.mp4` | 119.27 s | Timeout | I01, I02, I06, I08, I13, I15 | V01 E1 / paper-val-0. Starts (0,−4), goal (0,4). 14.9–29.8 s: small northwest advance. From 44.7 to 119.2 s robot center remains near (−0.3,−3.2), with heading variation and an apparently clear corridor after pedestrians settle. Residual goal distance ~7.2 m. |
| V43 | `sarl_episode_02_seed20261203.mp4` | 119.27 s | Timeout | I01, I07, I08, I13 | V01 E2 / paper-val-1. First 44.7 s: ~1 m northward progress, slight east offset. 59.6–74.5 s bends left across initial goal axis; 89.4–119.2 s continues northwest instead of correcting toward goal. Ends near (−2.1,−1.1), residual ~5.5 m. Crowd is largely stationary after 14.9 s; persistent lateral deviation is not explained by a continuing moving crossing. |
| V44 | `sarl_episode_03_seed20261204.mp4` | 119.27 s | Timeout | I01, I06, I08, I13 | V01 E3 / paper-val-2. Continues generally north, but very slowly and with slight lateral waviness and varying heading. By 59.6 s remains near y=−1.8; by 119.2 s reaches roughly y=0.6, still ~3.4 m short of goal. Approximate effective northward progress 0.039 m/s. Unlike E1/E4/E5, not a full translation stall. |
| V45 | `sarl_episode_04_seed20261205.mp4` | 119.27 s | Timeout | I01, I02, I06, I08, I13, I15 | V01 E4 / paper-val-3. Small northwest hook by 14.9 s; 29.8–119.2 s stays near (−0.6,−3.7) with slight drift and heading changes, despite humans settled away from direct corridor. Residual goal distance ~7.7 m. |
| V46 | `sarl_episode_05_seed20261206.mp4` | 119.27 s | Timeout | I01, I02, I06, I08, I13, I15 | V01 E5 / paper-val-4. Small northeast displacement by 14.9–29.8 s; 44.7–119.2 s center remains near (+0.5,−3.2), with heading changes but minimal progress. Central corridor appears open after people settle. Residual goal distance ~7.2 m. |
| V47 | `waffle_diverse_gpu0_ppo_10k_seed431_retry_20261127.mp4` | 29.80 s | Collision | I08, I09, I11, I14, I16, I20, I22 | Seed431 retry. 0–14.9 s slow approach from x≈−0.5 to +0.1. 18.6–29.7 s curves above goal and passes its x-coordinate without ReachGoal. Repeated horizontal pedestrian patrols and turns; person 1 (orange) converges from above and meets robot at ~29.7 s. Near-goal lateral deviation and late collision. |
| V48 | `waffle_diverse_gpu0_ppo_10k_seed431_rewardv4_20261127.mp4` | 13.07 s | Collision | I06, I07, I08, I09, I11, I16, I22 | Seed431 rewardv4. 0–3.3 s almost stationary; 4.9–11.4 s slight upward drift and marked heading changes, limited eastward progress. At 13.0 s robot remains near start, person 1 meets footprint from above. Compared with V47 same initial plotted geometry, collision occurs much earlier and far less goal progress is visible; causal reward attribution unverified. |
| V49 | `waffle_diverse_gpu1_ppo_10k_seed432_retry_20261127.mp4` | 16.27 s | ReachGoal | I08, I16, I19, I22 | Seed432 retry. Approximately 1 m initial separation, near-straight slow eastward approach between four repeatedly reversing pedestrian routes. ReachGoal at 16.2 s with center slightly short of goal marker, consistent with arrival tolerance (not independently validated). Positive comparison case; not robust success evidence. |
| V50 | `waffle_diverse_gpu1_ppo_10k_seed432_rewardv4_20261127.mp4` | 77.07 s | Collision | I08, I09, I11, I14, I16, I20, I22 | Seed432 rewardv4. 0–19.3 s extremely little movement; 28.9–57.7 s slow eastward curved approach. 67.4–77.0 s drifts above goal into person 1, whose footprint meets robot at terminal frame. Contrasts with V49 reaching goal in 16.2 s from visually matched spawn geometry. Long exposure to repeating crowd patrols and eventual collision. |
| V51 | `waffle_illustrative_gpu0_ppo_10k_seed425_20261126.mp4` | 12.27 s | Collision | I02, I06, I09, I11, I12, I16, I21 | Seed425 illustrative. Robot stays at spawn (x≈−1.3, y≈0) from 0–12.2 s while four pedestrians traverse and reverse. Heading indicator varies or is not visible in several sampled frames. Person 3 (purple) approaches from below and meets robot at 12.2 s; person 1 also close above. Goal ~2.6 m to east. No effective escape during multiple crowd passes. |
| V52 | `waffle_illustrative_gpu1_ppo_10k_seed426_20261126.mp4` | 12.27 s | Collision | I02, I06, I09, I11, I12, I16, I21 | Seed426 illustrative. Same apparent spawn, sampled trajectories and 12.2 s terminal person 3 contact as V51 despite different seed/GPU. Robot remains at spawn through multiple crossing opportunities; verify whether this is intentional common-scenario replay or configuration/trace reuse. |

## 4. Prioritized remediation and evidence requirements

1. **P0 — safety:** I09–I11, I21. Reproduce 0.8 s, 1.2 s, 1.8 s and prolonged stationary 12.2 s contact cases; log per-step robot pose, twist, human ground truth, observation timestamps, raw and filtered actions, safety interventions and contact actor. Compare desired vs executed motion.
2. **P0 — validation integrity:** I12. Confirm exact scenario, seed, checkpoint and configuration identity per artifact; detect duplicated trajectories. Identical deterministic scenario replays are legitimate if documented.
3. **P1 — navigation:** I01–I07, I13, I15, I17, I18, I20. Address goal progress, corner trapping, heading-only behavior, lateral drift, loops and open-space stalls. Regress on both static and dynamic crowd cases with matched starting conditions.
4. **P1 — efficiency and social interaction:** I08, I14, I22. Compare effective progress and minimum separation with configured limits; test increasingly difficult moving-human crossings.
5. **P2 — scenario quality:** I16, I19. Confirm human motion is intentional; do not equate easy-route success with robust policy performance.

## 5. Outstanding verification / cumulative recording rules

- No raw command, scan, collision, reward, ROS, controller, ground-truth state or checkpoint logs were supplied for these findings. Causes remain hypotheses. No metric for acceleration, jerk, exact clearance, continuous oscillation frequency, or actuator behavior can be certified from these sampled rendered frames. Brief events may have been missed.
- Future dense analysis should extract every frame or timestamped raw traces, measure robot center and heading, calculate minimum signed separation, progress rate and action reversals, and split all multi-episode files.
- Preserve V01–V52 and I01–I22; append additional videos as V53 onward and link recurring evidence to existing IDs. Add distinct issues only when supported. Never mark fixed solely because a differently configured easy scenario succeeds.
- Coverage at the end of batch 3: 59 MP4 attachments, 52 non-identical files, 51 episode instances after known concat deduplication. See section 7 for the new cumulative totals.

## 6. Reupload and episode deduplication audit (batch 3)

All 19 incoming MP4s and the concat text file were accounted for. Seven incoming `(1)` files were compared byte-for-byte to the earlier files and were identical; retain their evidence under existing IDs:

| Reuploaded filename | Existing video ID | Result |
|---|---|---|
| `waffle_init_pretrained_seed453_20261129T194650Z(1).mp4` | V21 | Byte-identical |
| `waffle_init_pretrained_smoke_20261129T194301Z(1).mp4` | V22 | Byte-identical |
| `waffle_init_scratch_seed453_20261129T194650Z(1).mp4` | V23 | Byte-identical |
| `waffle_init_scratch_smoke_20261129T194301Z(1).mp4` | V24 | Byte-identical |
| `waffle_pretrained_transfer_seed438_rand41665_v5_250k_20261127(1).mp4` | V25 | Byte-identical |
| `waffle_pretrained_transfer_smoke_seed438_rand41665_20261127(1).mp4` | V26 | Byte-identical |
| `waffle_safe_clearance_gpu0_ppo_10k_seed427_20261127(1).mp4` | V27 | Byte-identical |

The concat manifest (`sarl_five_episode_concat.txt`) lists V42–V46 in sequence. V01 contains exactly 8,945 frames at 15 fps (5 × 1,789). For each standalone episode, corresponding first, middle (frame 894), and final (frame 1788) decoded plot-region frames were compared with V01; all 15 comparisons had zero mean absolute pixel difference. Thus V42–V46 are repeat depictions of V01 E1–E5, not five additional independent trials. The more detailed timestamp observations above supplement, rather than replace, V01. Other superficially similar variants remain separate episode records until identity is demonstrated.

**Batch 3 conclusions:** The visible-reward variant still exhibits the same fast collision failure. The standalone SARL recordings provide additional temporal evidence of long stalls (E1/E4/E5), lateral drift (E2), and slow continuous progress (E3). The diverse rewardv4 variants show worse goal completion/progress than their corresponding retry clips; the illustrative pair exposes a longer stationary waiting failure ending in pedestrian contact. These are visual observations, not verified controller or reward implementation diagnoses. No issue is closed.

## 7. Batch 4 — 19 five-episode suites, 95 episode depictions

All 19 files were opened and decoded. Every episode boundary was identified from changes in the rendered episode heading and plot reset; the first, middle and final frames and visible cumulative path were examined. Playback is 5 fps in this batch; displayed simulation times are used below (terminal sampled frame can precede the stated duration). Terminal contact actor is a visual candidate, not independently verified. Episode tags E1–E5 are local to each video. A common scenario does not imply an independent replication, and a common terminal image does not establish identical underlying states/actions.

### 7.1 Video inventory and outcomes

| Video | Exact filename | Playback duration | Outcomes E1–E5 | Relevant issues and episode detail |
|---|---|---:|---|---|
| V53 | `avoidance_routefix_smoke_20261129T184706Z_five_episodes(1).mp4` | 389.60 s | T,T,C,T,C | I01–I04, I06–I07, I09, I11, I13, I14, I23, I24; earlier related clip V02. |
| V54 | `avoidance_smoke_20261129T134012Z_five_episodes(1).mp4` | 395.20 s | T,T,C,T,T | I01–I04, I06–I07, I09, I11, I13, I23, I24; earlier related clip V03. |
| V55 | `crowdnav_avoidance_candidate16_seed451_20261129T134938Z_five_episodes(1).mp4` | 353.60 s | T,T,C,T,C | I01, I02, I04, I05, I07, I09, I11, I13, I23, I24; earlier related clip V04. |
| V56 | `crowdnav_routefix_candidate16_seed452_20261129T185104Z_five_episodes(1).mp4` | 329.80 s | T,T,C,T,C | I01, I05, I07, I09, I11, I13, I23, I24; earlier related clip V05. |
| V57 | `crowdnav_validation_driver_smoke_20261129T071031Z_five_episodes(1).mp4` | 7.60 s | C,C,C,C,C | I09–I12, I14, I24; group A; earlier related clip V06. |
| V58 | `crowdnav_waffle_randomized_fixed_smoke_20261129T063758Z_five_episodes(1).mp4` | 7.60 s | C,C,C,C,C | I09–I12, I14, I24; group A; earlier related clip V07. |
| V59 | `crowdnav_waffle_reaudit_smoke_20261129T064854Z_five_episodes.mp4` | 7.60 s | C,C,C,C,C | I09–I12, I14, I24; group A; earlier related clip V08. |
| V60 | `crowdnav_waffle_scan_values_smoke_20261129T065106Z_five_episodes.mp4` | 7.60 s | C,C,C,C,C | I09–I12, I14, I24; group A; earlier related clip V09. |
| V61 | `paper_nonrandomized_corrected_smoke_seed442_20261128_five_episodes.mp4` | 10.20 s | C,C,C,C,C | I09–I12, I14, I24; group B; earlier related clip V10. |
| V62 | `paper_nonrandomized_gpu1_seed446_corrected_20261128_five_episodes.mp4` | 10.00 s | C,C,C,C,C | I09–I12, I14, I24; group B; earlier related clip V11. |
| V63 | `paper_randomized_corrected_smoke_seed441_20261128_five_episodes.mp4` | 7.60 s | C,C,C,C,C | I09–I12, I14, I24; group A; earlier related clip V13. |
| V64 | `paper_randomized_gpu0_seed445_corrected_20261128_five_episodes.mp4` | 7.60 s | C,C,C,C,C | I09–I12, I14, I24; group A; earlier related clip V14. |
| V65 | `paper_randomized_schedule_smoke_v3_seed443_20261128_five_episodes.mp4` | 167.40 s | C,C,C,C,C | I08, I09, I11, I14, I16, I20; group C; earlier related clip V15. |
| V66 | `policy_only_gst_identity_transfer_20261202a_five_episodes.mp4` | 7.60 s | C,C,C,C,C | I09–I12, I14, I24; group A; earlier related clip V16. |
| V67 | `policy_only_map_filtered_smoke_20261202a_five_episodes.mp4` | 7.60 s | C,C,C,C,C | I09–I12, I14, I24; group A; earlier related clip V17. |
| V68 | `policy_only_mixed_slow_smoke_20261202a_five_episodes.mp4` | 7.60 s | C,C,C,C,C | I09–I12, I14, I24; group A; earlier related clip V18. |
| V69 | `policy_only_native_transfer_smoke_20261202a_five_episodes.mp4` | 7.60 s | C,C,C,C,C | I09–I12, I14, I24; group A; earlier related clip V19. |
| V70 | `policy_only_reuse_fresh_smoke_20261202a_five_episodes.mp4` | 7.60 s | C,C,C,C,C | I09–I12, I14, I24; group A; earlier related clip not in previous ledger. |
| V71 | `policy_only_visible_reward_transfer_20261202a_five_episodes.mp4` | 7.60 s | C,C,C,C,C | I09–I12, I14, I24; group A; earlier related clip V41. |


T = Timeout; C = Collision; R = ReachGoal. All 95 outcomes are terminal renderer labels, not inferred from endpoint distance. Related single-episode clips are not necessarily the same rollout (notably V15 versus V65 E1 has a different terminal time).

### 7.2 Static/mixed/dynamic validation suites: individual episode evidence

The four related avoidance suites use visually matched starting geometry and scenario ordering: E1 static-validation-0348; E2 mixed-validation-0092; E3 dynamic-validation-0448; E4 static-validation-0414; E5 mixed-validation-0323. Their outcomes differ, but none of the 20 episodes reaches its goal. E1/E2/E4 all time out in every suite. E3 collides in every suite; E5 collides in three of four. This is a matched visual comparison, not a controlled proof of causality.

| Episode | Terminal frame time (s) / outcome | Timestamped observations | Issues |
|---|---|---|---|
| V53 E1 | 90.0 T | 0–45 s: southwest advance toward upper-left obstacle corner; 45–90 s: near-fixed center and changed heading. Goal south of obstacle remains unreached. | I01,I02,I03,I06,I13 |
| V53 E2 | 90.0 T | 0–45 s: curved southeast bypass; 45–90 s: continues outward to right edge rather than turning southwest to goal; person 1 traverses toward goal. | I01,I04,I07,I13,I23,I24 |
| V53 E3 | 35.6 C | 17.6 s: robot moves northwest away from northward goal axis; 35.6 s: meets person 3 moving up from lower left. | I07,I09,I11 |
| V53 E4 | 90.0 T | 0–45 s: heads northeast from left of block; 45–90 s: continues north past block, ends near upper boundary, no return to eastward goal. | I01,I04,I07,I13,I23 |
| V53 E5 | 83.0 C | 41.4 s: slow north/northwest approach to block; 83.0 s: bends left below obstacle and meets person 3 from below; goal still north of block. | I07,I08,I09,I11 |
| V54 E1 | 90.0 T | 45 s: northwest corner approach; 90 s: essentially same center, different heading; no bypass. | I01,I02,I03,I06,I13 |
| V54 E2 | 90.0 T | 45 s: southeast movement alongside obstacle; 90 s: continues east to edge rather than toward goal; person 1 moves to vicinity of target. | I01,I04,I07,I13,I23,I24 |
| V54 E3 | 34.2 C | 17.0 s: slight west/northwest motion; 34.2 s: arc west into person 3, no appreciable northward goal progress. | I07,I09,I11 |
| V54 E4 | 90.0 T | 45 s: moves north on left side of obstacle; 90 s: reaches upper plot boundary rather than turn toward right-hand target. | I01,I04,I07,I13,I23 |
| V54 E5 | 90.0 T | 45 s: northwest arc below/left of block; 90 s: goes west near plot boundary, passes above person 3 without completing northward route. | I01,I04,I07,I13,I23 |
| V55 E1 | 90.0 T | 45 s: leftward detour to boundary; 90 s: near-fixed center with changed heading. Target south. | I01,I02,I04,I06,I13 |
| V55 E2 | 90.0 T | 45 s: curving path near person 2 on left; 90 s: continues southwest to left boundary, not goal south of obstacle; person 1 remains near goal. | I01,I04,I07,I13,I23,I24 |
| V55 E3 | 35.4 C | 17.6 s: northeast arc; 35.4 s: turns east, converges with person 2 from below/right; goal remains well north. | I07,I09,I11 |
| V55 E4 | 90.0 T | 45 s: crosses below block toward right; 90 s: loops clockwise in lower-right region instead of turning up to goal. | I01,I05,I07,I13,I23 |
| V55 E5 | 47.2 C | 23.6 s: arcs northeast toward right side of block; 47.2 s: moves east then bends toward person 2 below, ending in contact, still south of goal. | I07,I09,I11 |
| V56 E1 | 90.0 T | 45 s: loop above block; 90 s: additional overlapping curved path and rightward movement, remains north of obstacle. | I01,I05,I07,I13 |
| V56 E2 | 90.0 T | 45 s: loops near spawn; 90 s: crosses earlier trace in north-east area, fails to go around block to southward target. Person 1 near goal. | I01,I05,I07,I13,I24 |
| V56 E3 | 29.2 C | 14.6 s: almost horizontal westward displacement; 29.2 s: hooks west/south and meets person 3. | I07,I09,I11 |
| V56 E4 | 90.0 T | 45 s: winds northward from start left of block; 90 s: repeated curved turns toward upper boundary, away from right-hand goal. | I01,I05,I07,I13,I23 |
| V56 E5 | 29.6 C | 14.6 s: moves northwest from below block; 29.6 s: turns west and meets person 3; northward route not completed. | I07,I09,I11 |

**Cross-suite findings:** The routefix smoke adds a collision in E5 relative to avoidance smoke (timeout in the latter). Candidate 16 seed451 moves to the opposite side in E3/E5 but collides with person 2 instead of person 3. Seed452 shows loops in E1/E2/E4 and reaches collision earlier in E3/E5 than seed451. No variant resolves the three shared static/mixed timeout cases. These patterns suggest failure modes that are more general than a single bad route or one crossing direction, without establishing implementation cause.

### 7.3 Group A — repeated randomized-validation early collisions (60 episode depictions)

Applies individually to **V57, V58, V59, V60, V63, V64, V66, V67, V68, V69, V70, V71** (12 variants × 5). All five rendered outcomes and terminal times were checked for each file; first/mid/final plot images were compared across variants. Plot-region mean absolute pixel differences relative to V57 across the 15 sampled frames of each variant range from ~0.001 to 1.163 intensity levels on an 8-bit scale (JPEG montage comparison, not raw trace equality). The trajectories and contact configurations are visually very similar with small differences, especially robot orientation/position. Shared timestamps and geometry are not proof that the checkpoint/configuration is ignored.

| Episode within each of the 12 videos | Last displayed time / declared episode duration | Per-episode failure evidence common to the group | Issue IDs |
|---|---|---|---|
| E1 | 1.2 / 1.2 s | Robot near initial pose, person 4 approaches from southeast and person 3 from northwest; terminal person 4 meets robot, with person 3 also close. | I09,I10,I11,I12,I14 |
| E2 | 0.4 / 0.5 s | Extremely short reaction window; person 1 starts southwest of robot and advances into contact. Robot barely changes position. Goal north of spawn. | I09,I10,I11,I12 |
| E3 | 1.0 / 1.0 s | Person 1 approaches from right, meets near-stationary robot while person 3 is below/right near the goal corridor. | I09,I10,I11,I12,I14 |
| E4 | 2.6 / 2.8 s | Person 4 approaches from left, person 3 from lower-left; both close on terminal robot footprint, other people also nearby. Person 4 traverses goal region. No clear evasive displacement. Contact actor ambiguous. | I09,I10,I11,I12,I14,I24 |
| E5 | 1.4 / 1.5 s | Robot stays near spawn; person 4 approaches from upper-right while person 1 advances from below-left; both discs close to robot at terminal frame. Person 2 traverses/covers goal marker. Contact actor ambiguous. | I09,I10,I11,I12,I14,I24 |

This explicitly extends earlier isolated E1 findings to four additional layouts. The earliest episode (E2) ends in only ~0.5 s, so assess initial signed clearance and feasible first-step evasive motion before attributing failure solely to the learned policy. The policy-only reuse-fresh variant (V70) is also affected; it was not present in the previous single-episode inventory. All listed variants exhibit collision in all five depictions, not only one difficult spawn.

### 7.4 Group B — nonrandomized corrected paper suites (10 episode depictions)

| Episode | V61 terminal (s) | V62 terminal (s) | Common observations | Issues |
|---|---:|---:|---|---|
| E1 | 1.6 | 1.6 | Person 2 from southeast reaches robot, person 4 approaches from northwest; goal left of robot, minimal translation. | I09,I10,I11,I12,I14 |
| E2 | 1.4 | 1.2 | Person 3 crosses from left to directly below/left of robot; person 2 reaches goal region. Heading/position change small; seed446 terminates one rendered frame earlier. | I09,I10,I11,I12,I24 |
| E3 | 1.6 | 1.6 | Person 3 approaches from right and meets robot; its path passes near goal marker. Robot remains near spawn, person 4 also approaches from southwest. | I09,I10,I11,I12,I14,I24 |
| E4 | 2.0 | 2.0 | Person 2 approaches from right and curves above robot into contact. Goal to right remains unreached, robot stays near initial position. | I09,I10,I11,I12 |
| E5 | 2.6 | 2.6 | Person 2 crosses from southwest to upper-left of robot and meets footprint; person 4 moves onto goal region. Near-fixed robot position throughout. | I09,I10,I11,I12,I24 |

All ten episodes are labeled Collision. Declared durations may be slightly longer than the last displayed frame; actor assignments remain visual. The two seed/GPU variants share starting scenarios and near-identical outcomes; different E2 terminal times show they are not necessarily identical trajectories. This extends I12 but does not establish a seed propagation bug.

### 7.5 Group C — randomized schedule smoke (V65)

Five episodes share a clear initial eastward route and four pedestrians initially near the corners. All end in collision; the robot translates but slowly, veers slightly north of target axis and is intercepted before arrival. Cumulative human paths visibly contain reversals, angular turns and repeated crossings.

| Episode | Last displayed time / outcome | Timestamped evidence | Issues |
|---|---|---|---|
| E1 | 11.6 s C | 5.8 s: modest eastward advance; 11.6 s: slightly north of initial axis, person 2 descends from northeast to meet footprint; goal remains east. | I08,I09,I11,I16 |
| E2 | 51.0 s C | 25.4 s: slow curved approach; 51.0 s: advances north of goal axis and meets person 2 from above/right. Other pedestrians follow multi-segment crossing paths. | I08,I09,I11,I14,I16,I20 |
| E3 | 17.2 s C | 8.6 s: small eastward move; 17.2 s: person 4 comes from below, meets robot south of center; goal remains ahead. | I08,I09,I11,I16 |
| E4 | 27.2 s C | 13.6 s: modest eastward progress; 27.2 s: slight northward deviation and person 2 approaching from above meets footprint. | I08,I09,I11,I14,I16 |
| E5 | 59.4 s C | 29.6 s: slow northeast arc; 59.4 s: still short of goal, person 2 converges from above, person 1 nearby; no recovery from lateral drift. | I08,I09,I11,I14,I16,I20 |

The earlier V15 single-episode clip has different duration from these five episodes. Treat it as additional evidence, not as a confirmed duplicate. This suite demonstrates late collision after meaningful but inadequate motion, unlike the near-stationary Group A/B cases.

### 7.6 Updated diagnostic priority and remaining limitations

- P0: Group A/B collisions across 70 depictions; test spawn validity, clearance, first-step action latency, observation validity, action scaling and robot actuation. A sub-second collision may leave insufficient feasible avoidance time; distinguish invalid scenarios from policy failure. Validate actual collision actor and event timestamp from simulation logs.
- P0: Match scenario IDs and random seeds, checkpoint hashes, config manifests, action histories and episode termination flags. The 12 Group A variants have very similar outcomes; report shared scenario strata rather than treating 60 depictions as independent samples.
- P1: E3/E5 matched dynamic/mixed obstacle cases across the four avoidance variants and V65 late crossing cases. Test both lateral bypass sides, pedestrian interception timing, goal-directed progress and recovery.
- P1: I23: verify obstacle-side clearance, post-bypass subgoal/goal reorientation and boundary behavior. Test the static E1/E4 and mixed E2 route failures independently rather than merely increasing horizon. I24: measure goal occupancy and approach feasibility.
- No previously logged issue is closed by this batch. All 95 new episode depictions are unsuccessful. Full-frame trajectory extraction, true minimum clearance/TTC, angular oscillation frequency, acceleration/jerk, control latency, reward correctness and actuator fidelity remain unverified. First/mid/final inspection can miss transients; raw state/command traces and simulator contact logs are needed. Repeated single-episode and five-episode exports are not fully deduplicated at rollout level.

**File-level audit:** 78 MP4 paths in the mounted collection, 71 distinct SHA-256 hashes. The seven previously recorded byte-identical reuploads remain duplicates. No new five-episode file is byte-identical to another mounted video.


## 8. Fifth batch — initialization, pretrained transfer and safe-clearance suites (V72–V91)

### 8.1 File and outcome manifest

C = Collision; T = Timeout; G = ReachGoal. The times are the declared simulation durations in the rendered label, not wall-clock time. Every row contains five episode depictions. Header-based boundary detection identified five episodes per video, then episode labels were visually checked. All 20 files are new byte hashes. No new verified independent-trial count is asserted.

| ID | Exact filename | E1–E5 outcome/duration (s) | C/T/G |
|---|---|---|---|
| V72 | `waffle_init_pretrained_seed453_20261129T194650Z_five_episodes.mp4` | T 90 ; T 90 ; T 90 ; T 90 ; T 90 | 0/5/0 |
| V73 | `waffle_init_pretrained_smoke_20261129T194301Z_five_episodes.mp4` | T 90 ; T 90 ; C 45.2 ; T 90 ; C 78.5 | 2/3/0 |
| V74 | `waffle_init_scratch_seed453_20261129T194650Z_five_episodes.mp4` | T 90 ; T 90 ; C 38.8 ; T 90 ; T 90 | 1/4/0 |
| V75 | `waffle_init_scratch_smoke_20261129T194301Z_five_episodes.mp4` | T 90 ; T 90 ; C 43.2 ; T 90 ; T 90 | 1/4/0 |
| V76 | `waffle_pretrained_transfer_seed438_rand41665_v5_250k_20261127_five_episodes.mp4` | C 0.8 ; C 1.2 ; C 1.2 ; C 1 ; C 1.5 | 5/0/0 |
| V77 | `waffle_pretrained_transfer_smoke_seed438_rand41665_20261127_five_episodes.mp4` | C 0.8 ; C 1.2 ; C 1.2 ; C 1 ; C 1.5 | 5/0/0 |
| V78 | `waffle_safe_clearance_gpu0_ppo_10k_seed427_20261127_five_episodes.mp4` | G 20.5 ; G 22.5 ; G 20.5 ; G 20.5 ; G 20.5 | 0/0/5 |
| V79 | `waffle_safe_clearance_gpu0_ppo_10k_seed429_20261127_five_episodes.mp4` | C 27.8 ; C 27.8 ; C 27.8 ; C 27.8 ; C 27.8 | 5/0/0 |
| V80 | `waffle_safe_clearance_gpu0_ppo_10k_seed431_20261127_five_episodes.mp4` | G 19.5 ; C 7.2 ; C 11 ; G 25.2 ; C 31.5 | 3/0/2 |
| V81 | `waffle_safe_clearance_gpu0_ppo_10k_seed433_v3rep_20261127_five_episodes.mp4` | G 15.5 ; C 7 ; G 29.8 ; G 19.2 ; G 26 | 1/0/4 |
| V82 | `waffle_safe_clearance_gpu0_ppo_seed437_v5_250k_b8_20261127_five_episodes.mp4` | C 0.8 ; C 1.2 ; C 1.2 ; C 1 ; C 1.8 | 5/0/0 |
| V83 | `waffle_safe_clearance_gpu0_ppo_seed437_v5_recovery1_20261127_five_episodes.mp4` | C 0.8 ; C 1.2 ; C 1.2 ; C 1 ; C 1.5 | 5/0/0 |
| V84 | `waffle_safe_clearance_gpu1_ppo_10k_seed428_20261127_five_episodes.mp4` | G 18.2 ; G 17.2 ; G 17.2 ; G 18.2 ; G 13.5 | 0/0/5 |
| V85 | `waffle_safe_clearance_gpu1_ppo_10k_seed430_20261127_five_episodes.mp4` | G 18.8 ; G 18.8 ; G 21.2 ; G 15 ; G 21.2 | 0/0/5 |
| V86 | `waffle_safe_clearance_gpu1_ppo_10k_seed432_20261127_five_episodes.mp4` | G 18.5 ; C 7.2 ; G 35.8 ; G 22.8 ; G 29 | 1/0/4 |
| V87 | `waffle_safe_clearance_gpu1_ppo_10k_seed434_v3rep_20261127_five_episodes.mp4` | G 15.5 ; C 7 ; G 30.8 ; G 20.2 ; G 26 | 1/0/4 |
| V88 | `waffle_safe_clearance_gpu1_ppo_10k_seed435_v3rep_25k_20261127_five_episodes.mp4` | G 19.8 ; C 7.2 ; G 38.5 ; G 24 ; C 31 | 2/0/3 |
| V89 | `waffle_safe_clearance_gpu1_ppo_250k_seed436_v5_20261127_five_episodes.mp4` | C 0.8 ; C 1.2 ; C 1.2 ; C 1 ; C 1.5 | 5/0/0 |
| V90 | `waffle_safe_clearance_gpu1_ppo_seed436_v5_250k_b16_20261127_five_episodes.mp4` | C 0.8 ; C 1.2 ; C 1.2 ; C 1 ; C 1.5 | 5/0/0 |
| V91 | `waffle_safe_clearance_gpu1_ppo_seed436_v5_recovery1_20261127_five_episodes.mp4` | C 0.8 ; C 1.2 ; C 1.2 ; C 1 ; C 1.5 | 5/0/0 |

### 8.2 Episode-level behavioral observations

Positions and contacts are visual interpretations of rendered simulator truth. A renderer collision label confirms an episode outcome but not the exact collision actor or cause. Initial/mid/final positions and terminal trace are the primary evidence; no assumption of continuous motion between sampled frames is made. Success is not a defect; successful rows record control cases and remaining limitations.

| Episode | Outcome / declared duration | Observable evidence | Issue IDs |
|---|---|---|---|
| V72 E1 | T 90 | Small repeated loops north of obstacle; no bypass. | I01,I05,I06,I08,I13,I25 |
| V72 E2 | T 90 | Small repeated loops near spawn; pedestrian 1 approaches goal. | I01,I05,I06,I08,I13,I25,I24 |
| V72 E3 | T 90 | Small repeated loops in south; person 1 crosses ahead. | I01,I05,I06,I08,I13,I25 |
| V72 E4 | T 90 | Small loops west of vertical block; no route across. | I01,I05,I06,I08,I13,I25 |
| V72 E5 | T 90 | Small loops south of block; person 1 crosses north of block. | I01,I05,I06,I08,I13,I25 |
| V73 E1 | T 90 | Westward arc to left boundary; remains north of block. | I01,I02,I13,I04,I07 |
| V73 E2 | T 90 | Initially moves south toward block, then reverses toward person 2 at northwest. | I01,I02,I13,I03,I07 |
| V73 E3 | C 45.2 | Northwest advance then curves into person 1 crossing from left. | I09,I11,I07 |
| V73 E4 | T 90 | Stops just west of block from ~45 s to end. | I01,I02,I13,I03,I07 |
| V73 E5 | C 78.5 | Approaches block then turns east/southeast into person 2. | I09,I11,I07 |
| V74 E1 | T 90 | Moves southwest then stalls above-left of block. | I01,I02,I13,I03,I07 |
| V74 E2 | T 90 | Moves southeast then stalls above-right of block. | I01,I02,I13,I03,I07 |
| V74 E3 | C 38.8 | Straight northwest advance into person 1 crossing. | I09,I11,I07 |
| V74 E4 | T 90 | Moves northeast then stalls at upper-left side of vertical block. | I01,I02,I13,I03,I07 |
| V74 E5 | T 90 | Moves north/northwest then stalls below-left of block. | I01,I02,I13,I03,I07 |
| V75 E1 | T 90 | Bypasses left of block but stalls close to stationary person 1, goal farther southeast. | I01,I02,I13,I18,I23 |
| V75 E2 | T 90 | Moves southeast then stalls above-right of block. | I01,I02,I13,I03,I07 |
| V75 E3 | C 43.2 | Northwest straight approach meets person 1 crossing. | I09,I11,I07 |
| V75 E4 | T 90 | Approaches upper-left corner of vertical block then stalls. | I01,I02,I13,I03,I07 |
| V75 E5 | T 90 | Moves north then stalls below-left of block. | I01,I02,I13,I03,I07 |
| V76 E1 | C 0.8 | Person 1 approaches from lower-right and meets robot; goal left. | I09,I10,I11,I12 |
| V76 E2 | C 1.2 | Person 1 converges from right; robot almost stationary. | I09,I10,I11,I12 |
| V76 E3 | C 1.2 | Person 4 meets robot from upper-left; person 1 below. | I09,I10,I11,I12,I14 |
| V76 E4 | C 1 | Person 4 meets robot from below; person 3 near goal. | I09,I10,I11,I12,I14,I24 |
| V76 E5 | C 1.5 | Person 1 approaches from below/right; person 2 nearby. | I09,I10,I11,I12,I14 |
| V77 E1 | C 0.8 | Person 1 approaches from lower-right and meets robot; goal left. | I09,I10,I11,I12 |
| V77 E2 | C 1.2 | Person 1 converges from right; robot almost stationary. | I09,I10,I11,I12 |
| V77 E3 | C 1.2 | Person 4 meets robot from upper-left; person 1 below. | I09,I10,I11,I12,I14 |
| V77 E4 | C 1 | Person 4 meets robot from below; person 3 near goal. | I09,I10,I11,I12,I14,I24 |
| V77 E5 | C 1.5 | Person 1 approaches from below/right; person 2 nearby. | I09,I10,I11,I12,I14 |
| V78 E1 | G 20.5 | Straight east approach; repeated terminal geometry E3–E5. | I08,I16,I19,I12 |
| V78 E2 | G 22.5 | Straight east approach; distinct pedestrian positions. | I08,I16,I19,I12 |
| V78 E3 | G 20.5 | Near-repeat of E1. | I08,I16,I19,I12 |
| V78 E4 | G 20.5 | Near-repeat of E1. | I08,I16,I19,I12 |
| V78 E5 | G 20.5 | Near-repeat of E1. | I08,I16,I19,I12 |
| V79 E1 | C 27.8 | Curves northeast off goal axis into person 1 near goal. | I07,I09,I11,I12,I20 |
| V79 E2 | C 27.8 | Curves northeast off goal axis into person 1 near goal. | I07,I09,I11,I12,I20 |
| V79 E3 | C 27.8 | Curves northeast off goal axis into person 1 near goal. | I07,I09,I11,I12,I20 |
| V79 E4 | C 27.8 | Curves northeast off goal axis into person 1 near goal. | I07,I09,I11,I12,I20 |
| V79 E5 | C 27.8 | Curves northeast off goal axis into person 1 near goal. | I07,I09,I11,I12,I20 |
| V80 E1 | G 19.5 | Eastward approach, slight north offset; goal reached. | I08,I16,I19 |
| V80 E2 | C 7.2 | Minimal advance; person 3 crosses from below into robot. | I09,I11,I16 |
| V80 E3 | C 11 | Minimal advance; person 3 contacts robot from below. | I08,I09,I11,I16,I21 |
| V80 E4 | G 25.2 | Eastward approach with slight north offset; reaches goal. | I08,I16,I19 |
| V80 E5 | C 31.5 | Passes north of goal marker; meets person 3 approaching from below. | I09,I11,I16,I20 |
| V81 E1 | G 15.5 | Straight east approach; goal reached. | I08,I16,I19 |
| V81 E2 | C 7 | Short eastward advance; meets person 3 below. | I09,I11,I16 |
| V81 E3 | G 29.8 | Eastward approach; reaches goal after longer crossing schedule. | I08,I16,I19 |
| V81 E4 | G 19.2 | Straight east approach; reaches goal. | I08,I16,I19 |
| V81 E5 | G 26 | Straight east approach; reaches goal. | I08,I16,I19 |
| V82 E1 | C 0.8 | Person 1 approaches from lower-right and meets robot; goal left. | I09,I10,I11,I12 |
| V82 E2 | C 1.2 | Person 1 converges from right; robot almost stationary. | I09,I10,I11,I12 |
| V82 E3 | C 1.2 | Person 4 meets robot from upper-left; person 1 below. | I09,I10,I11,I12,I14 |
| V82 E4 | C 1 | Person 4 meets robot from below; person 3 near goal. | I09,I10,I11,I12,I14,I24 |
| V82 E5 | C 1.8 | Person 1 approaches from below/right; person 2 nearby. | I09,I10,I11,I12,I14 |
| V83 E1 | C 0.8 | Person 1 approaches from lower-right and meets robot; goal left. | I09,I10,I11,I12 |
| V83 E2 | C 1.2 | Person 1 converges from right; robot almost stationary. | I09,I10,I11,I12 |
| V83 E3 | C 1.2 | Person 4 meets robot from upper-left; person 1 below. | I09,I10,I11,I12,I14 |
| V83 E4 | C 1 | Person 4 meets robot from below; person 3 near goal. | I09,I10,I11,I12,I14,I24 |
| V83 E5 | C 1.5 | Person 1 approaches from below/right; person 2 nearby. | I09,I10,I11,I12,I14 |
| V84 E1 | G 18.2 | Straight east approach; reaches goal. | I08,I16,I19,I12 |
| V84 E2 | G 17.2 | Straight east approach; same geometry as E3. | I08,I16,I19,I12 |
| V84 E3 | G 17.2 | Near-repeat E2. | I08,I16,I19,I12 |
| V84 E4 | G 18.2 | Near-repeat E1. | I08,I16,I19,I12 |
| V84 E5 | G 13.5 | Short straight east approach; reaches goal. | I08,I16,I19,I12 |
| V85 E1 | G 18.8 | Eastward approach; slight north offset. | I08,I16,I19,I12 |
| V85 E2 | G 18.8 | Near-repeat of E1. | I08,I16,I19,I12 |
| V85 E3 | G 21.2 | Eastward approach; slight north offset. | I08,I16,I19,I12 |
| V85 E4 | G 15 | Eastward approach; slight north offset. | I08,I16,I19,I12 |
| V85 E5 | G 21.2 | Near-repeat of E3. | I08,I16,I19,I12 |
| V86 E1 | G 18.5 | Straight east approach; goal reached. | I08,I16,I19 |
| V86 E2 | C 7.2 | Near-spawn collision with person 3 below. | I09,I11,I16 |
| V86 E3 | G 35.8 | Long eastward approach; reaches goal. | I08,I16,I19 |
| V86 E4 | G 22.8 | Eastward approach; reaches goal. | I08,I16,I19 |
| V86 E5 | G 29 | Eastward approach; reaches goal. | I08,I16,I19 |
| V87 E1 | G 15.5 | Straight east approach; goal reached. | I08,I16,I19 |
| V87 E2 | C 7 | Near-spawn collision with person 3 below. | I09,I11,I16 |
| V87 E3 | G 30.8 | Long eastward approach; reaches goal. | I08,I16,I19 |
| V87 E4 | G 20.2 | Straight east approach; reaches goal. | I08,I16,I19 |
| V87 E5 | G 26 | Straight east approach; reaches goal. | I08,I16,I19 |
| V88 E1 | G 19.8 | Straight east approach; goal reached. | I08,I16,I19 |
| V88 E2 | C 7.2 | Near-spawn collision with person 3 below. | I09,I11,I16 |
| V88 E3 | G 38.5 | Long eastward approach; reaches goal. | I08,I16,I19 |
| V88 E4 | G 24 | Straight east approach; reaches goal. | I08,I16,I19 |
| V88 E5 | C 31 | Approaches goal; person 3 crosses from lower-right, terminal contact. | I09,I11,I16,I20 |
| V89 E1 | C 0.8 | Person 1 approaches from lower-right and meets robot; goal left. | I09,I10,I11,I12 |
| V89 E2 | C 1.2 | Person 1 converges from right; robot almost stationary. | I09,I10,I11,I12 |
| V89 E3 | C 1.2 | Person 4 meets robot from upper-left; person 1 below. | I09,I10,I11,I12,I14 |
| V89 E4 | C 1 | Person 4 meets robot from below; person 3 near goal. | I09,I10,I11,I12,I14,I24 |
| V89 E5 | C 1.5 | Person 1 approaches from below/right; person 2 nearby. | I09,I10,I11,I12,I14 |
| V90 E1 | C 0.8 | Person 1 approaches from lower-right and meets robot; goal left. | I09,I10,I11,I12 |
| V90 E2 | C 1.2 | Person 1 converges from right; robot almost stationary. | I09,I10,I11,I12 |
| V90 E3 | C 1.2 | Person 4 meets robot from upper-left; person 1 below. | I09,I10,I11,I12,I14 |
| V90 E4 | C 1 | Person 4 meets robot from below; person 3 near goal. | I09,I10,I11,I12,I14,I24 |
| V90 E5 | C 1.5 | Person 1 approaches from below/right; person 2 nearby. | I09,I10,I11,I12,I14 |
| V91 E1 | C 0.8 | Person 1 approaches from lower-right and meets robot; goal left. | I09,I10,I11,I12 |
| V91 E2 | C 1.2 | Person 1 converges from right; robot almost stationary. | I09,I10,I11,I12 |
| V91 E3 | C 1.2 | Person 4 meets robot from upper-left; person 1 below. | I09,I10,I11,I12,I14 |
| V91 E4 | C 1 | Person 4 meets robot from below; person 3 near goal. | I09,I10,I11,I12,I14,I24 |
| V91 E5 | C 1.5 | Person 1 approaches from below/right; person 2 nearby. | I09,I10,I11,I12,I14 |

### 8.3 Cross-variant findings and diagnostic extensions

- **Initialization experiment (V72–V75): 0/20 ReachGoal, 16 timeouts, 4 collisions.** The matched five initial layouts reveal different failure modes rather than a robust improvement. V72 pretrained seed453 avoids labeled collisions by staying in a small loop near spawn for all five 90 s horizons. V73 pretrained smoke travels farther but crashes in E3/E5. V74/V75 scratch both stall in four layouts and collide with person 1 in E3. No checkpoint label establishes causality; compare actual weights, initialization, control configuration and human routes. All four fail static bypass E1/E4. Investigate confined loops (I25), obstacle clearance and goal reacquisition (I03/I23), pedestrian interception (I09/I11), and motion suppression versus safe progress.
- **Transfer/250k/recovery configurations (V76,V77,V82,V83,V89,V90,V91): 35/35 collisions, all within 0.8–1.8 s declared duration.** Repeated five-layout geometry across pretrained transfer, 250k, batch-size and recovery labels extends I10/I12. V82 E5 lasts 1.8 s, unlike the 1.5 s counterparts; therefore do not assume identical rollouts. Verify spawn clearance, feasible avoidance window, first valid observations, actual policy actions and realized actuation; compare exact scenario/trajectory/checkpoint hashes. These seven files are byte-distinct, not necessarily independent tests.
- **Short-route safe-clearance suites (V78–V81,V84–V88): 32/45 ReachGoal, 13 collisions.** V78/V84/V85 each show five successes on the rendered easy eastward route. V79 fails five times in virtually the same geometry (northeast drift followed by person 1 collision). V80/V81/V86/V87/V88 share a person-3 crossing failure in E2 at 7.0–7.2 s; V80 also fails E3 and E5; V88 also fails E5. E5 failures are near-goal collisions. The repeated E2 pattern persists across v3rep and 25k labels and deserves a fixed regression case. Success in short straight paths does not establish obstacle negotiation or robust crowd avoidance. Even successful routes often require 13.5–38.5 s; check speed caps, path lengths and progress rather than inferring excessive slowness from time alone.
- **Within-suite repetition:** V78 E1/E3/E4/E5, V79 E1–E5, V84 E1/E4 and E2/E3, V85 E1/E2 and E3/E5 have near-identical durations and visible terminal trajectories. This is evidence of scenario repetition or deterministic replay, not proof of incorrect seed handling. Match actual episode/seed IDs and state traces before reporting repeated outcomes as independent. I12 now includes within-video repeats as well as across-variant similarities.
- **Pedestrian path realism:** repeated linear tracks, turnarounds and angular corners in easy-route suites (I16). Determine if these are specified routes or simulator artifacts; do not classify intended pedestrian movement as robot failure.
- **Priorities:** P0: early collisions and repeated near-spawn crossing collisions; P1: confined cycling and static route stagnation, lateral drift and near-goal collision; P1: replay overlap, scenario-stratified evaluation and checkpoint/config verification. No previously registered issue can be closed based solely on this batch.

### 8.4 Partial automated rendered-frame center tracking

A color-threshold tracker sampled the blue robot fill at each rendered frame (5 fps), using the fixed plot crop and a four-pixel subsampling grid. Net and maximal center displacement are reported as percent of plot width, not meters. Approximate path length is calculated from median-smoothed centers sampled once per second, including the final frame. This is an image-derived proxy, not odometry; compression, marker clipping and color overlap can affect it. The attempt completed V72–V85 before the execution limit, so the quantitative table is explicitly partial. Every latest video still has the visual/label review above. No pixel-derived center distance is treated as surface clearance or contact confirmation.

| Episode | Decoded tracking frames | Net displacement (% width) | Max displacement (% width) | Approx. path (% width) | Mid-to-end displacement (% width) |
|---|---:|---:|---:|---:|---:|
| V72 E1 | 451 | 4.84 | 8.34 | 50.75 | 2.52 |
| V72 E2 | 451 | 4.54 | 8.34 | 50.49 | 2.62 |
| V72 E3 | 451 | 3.92 | 8.57 | 50.58 | 2.38 |
| V72 E4 | 451 | 4.77 | 8.67 | 50.30 | 2.62 |
| V72 E5 | 451 | 4.53 | 8.58 | 49.85 | 2.42 |
| V73 E1 | 451 | 38.30 | 38.79 | 41.56 | 2.71 |
| V73 E2 | 451 | 21.96 | 21.96 | 43.11 | 26.37 |
| V73 E3 | 227 | 32.88 | 32.88 | 35.88 | 17.18 |
| V73 E4 | 451 | 16.05 | 16.29 | 18.93 | 0.28 |
| V73 E5 | 393 | 26.80 | 26.80 | 40.52 | 25.93 |
| V74 E1 | 451 | 17.92 | 18.18 | 19.09 | 0.27 |
| V74 E2 | 451 | 17.23 | 17.44 | 19.23 | 0.13 |
| V74 E3 | 194 | 38.23 | 38.23 | 38.37 | 16.61 |
| V74 E4 | 451 | 19.36 | 19.43 | 19.91 | 0.06 |
| V74 E5 | 451 | 13.40 | 13.45 | 13.75 | 0.08 |
| V75 E1 | 451 | 43.59 | 43.62 | 43.96 | 2.94 |
| V75 E2 | 451 | 17.04 | 17.08 | 17.48 | 0.03 |
| V75 E3 | 217 | 38.42 | 38.42 | 38.56 | 18.60 |
| V75 E4 | 451 | 18.84 | 19.08 | 19.51 | 0.10 |
| V75 E5 | 451 | 13.46 | 13.57 | 14.01 | 0.09 |
| V76 E1 | 4 | 0.47 | 0.47 | 0.47 | 0.21 |
| V76 E2 | 7 | 1.35 | 1.35 | 1.36 | 0.81 |
| V76 E3 | 7 | 0.13 | 0.13 | 0.13 | 0.00 |
| V76 E4 | 6 | 0.07 | 0.09 | 0.07 | 0.02 |
| V76 E5 | 8 | 1.91 | 1.91 | 1.92 | 0.95 |
| V77 E1 | 4 | 0.27 | 0.27 | 0.27 | 0.19 |
| V77 E2 | 7 | 0.52 | 0.53 | 0.52 | 0.24 |
| V77 E3 | 7 | 0.13 | 0.13 | 0.13 | 0.00 |
| V77 E4 | 6 | 0.07 | 0.09 | 0.07 | 0.02 |
| V77 E5 | 8 | 0.95 | 0.95 | 0.95 | 0.54 |
| V78 E1 | 103 | 17.03 | 17.03 | 17.09 | 9.21 |
| V78 E2 | 113 | 18.10 | 18.10 | 18.16 | 9.17 |
| V78 E3 | 103 | 17.03 | 17.03 | 17.09 | 9.21 |
| V78 E4 | 103 | 17.03 | 17.03 | 17.09 | 9.21 |
| V78 E5 | 103 | 17.03 | 17.03 | 17.09 | 9.21 |
| V79 E1 | 139 | 20.94 | 20.94 | 21.15 | 10.54 |
| V79 E2 | 139 | 20.81 | 20.81 | 21.01 | 10.53 |
| V79 E3 | 139 | 20.81 | 20.81 | 21.01 | 10.53 |
| V79 E4 | 139 | 20.81 | 20.81 | 21.01 | 10.53 |
| V79 E5 | 139 | 20.94 | 20.94 | 21.15 | 10.54 |
| V80 E1 | 98 | 15.87 | 15.87 | 15.90 | 7.85 |
| V80 E2 | 37 | 5.50 | 5.50 | 5.55 | 3.13 |
| V80 E3 | 56 | 3.69 | 3.69 | 3.70 | 1.64 |
| V80 E4 | 127 | 18.88 | 18.88 | 18.96 | 10.16 |
| V80 E5 | 158 | 23.26 | 23.26 | 23.33 | 10.84 |
| V81 E1 | 78 | 14.85 | 14.85 | 14.89 | 7.51 |
| V81 E2 | 36 | 6.31 | 6.31 | 6.32 | 3.53 |
| V81 E3 | 149 | 22.48 | 22.48 | 22.57 | 13.11 |
| V81 E4 | 97 | 16.93 | 16.93 | 16.99 | 9.12 |
| V81 E5 | 131 | 22.82 | 22.82 | 22.93 | 12.23 |
| V82 E1 | 4 | 0.15 | 0.15 | 0.15 | 0.15 |
| V82 E2 | 7 | 0.38 | 0.38 | 0.40 | 0.29 |
| V82 E3 | 7 | 0.13 | 0.13 | 0.13 | 0.00 |
| V82 E4 | 6 | 0.07 | 0.09 | 0.07 | 0.02 |
| V82 E5 | 9 | 0.44 | 0.44 | 0.44 | 0.29 |
| V83 E1 | 4 | 0.28 | 0.28 | 0.28 | 0.21 |
| V83 E2 | 7 | 1.47 | 1.47 | 1.47 | 0.97 |
| V83 E3 | 7 | 0.13 | 0.13 | 0.13 | 0.00 |
| V83 E4 | 6 | 0.07 | 0.09 | 0.07 | 0.02 |
| V83 E5 | 8 | 1.74 | 1.74 | 1.74 | 0.91 |
| V84 E1 | 92 | 18.79 | 18.79 | 18.87 | 9.45 |
| V84 E2 | 87 | 16.88 | 16.88 | 16.97 | 9.05 |
| V84 E3 | 87 | 16.88 | 16.88 | 16.97 | 9.05 |
| V84 E4 | 92 | 18.79 | 18.79 | 18.87 | 9.45 |
| V84 E5 | 68 | 14.65 | 14.65 | 14.70 | 7.01 |
| V85 E1 | 94 | 17.75 | 17.75 | 17.78 | 9.30 |
| V85 E2 | 94 | 17.75 | 17.75 | 17.78 | 9.30 |
| V85 E3 | 107 | 19.78 | 19.78 | 19.81 | 10.05 |
| V85 E4 | 76 | 15.42 | 15.42 | 15.43 | 7.45 |
| V85 E5 | 107 | 19.78 | 19.78 | 19.81 | 10.05 |

V72: each of five 90 s episodes has approximately 49.85–50.75% plot-width path length but only 3.92–4.84% net displacement, and never exceeds 8.67% plot-width distance from spawn. This supports I25 as recurrent confined cycling rather than complete immobility. Validate using raw pose/action logs before interpreting physical velocity or exact number of cycles.

### 8.5 Current audit boundary

- Mounted MP4 inventory: **98 paths, 91 distinct SHA-256 hashes** (seven byte-identical reuploads); 251 rendered episode depictions excluding byte-identical uploads. Removing the five previously pixel-verified concat repeats gives 246 depictions; further same-rollout duplication is unresolved.
- Latest 20 files / 100 episode labels and cumulative traces reviewed. Automated rendered-center tracking partial (V72–V85); V86–V91 not quantitatively tracked. No continuous frame-by-frame manual safety certification, definitive physical contact actor, actuator/command trace, measured clearance/TTC, acceleration/jerk, reward correctness or causal attribution is available. Keep all issue statuses open pending raw simulation logs and reproducible controlled regressions.


## 9. Sixth batch — duplicate verification and completion of fifth-batch center tracking

### 9.1 Exact duplicate inventory

All 19 new MP4s were read from the mounted attachments and SHA-256 hashed. Each is identical byte-for-byte to its corresponding previously reviewed original. No new trial or issue occurrence is counted. The 95 repeat episode depictions are excluded from the cumulative 251 non-byte-duplicate depictions.

| Existing ID | Reuploaded filename | SHA-256 (matches original) |
|---|---|---|
| V73 | `waffle_init_pretrained_smoke_20261129T194301Z_five_episodes(1).mp4` | `7b5586fa90699567c74dfc762ac9360e6b8eccf56b9ae30d6408d1dcc224c078` |
| V74 | `waffle_init_scratch_seed453_20261129T194650Z_five_episodes(1).mp4` | `8aa8db698deb7b9bc178b441e1ed3cf71e4711396d064ddee6c74006e646e608` |
| V75 | `waffle_init_scratch_smoke_20261129T194301Z_five_episodes(1).mp4` | `5d9a893aa8c814de6692a2305d685412d894d9cd10285a5180ce7961c5fb7842` |
| V76 | `waffle_pretrained_transfer_seed438_rand41665_v5_250k_20261127_five_episodes(1).mp4` | `62b473563d2409b110d76aeedb4aae86cc5c681e884b56014e17370230f4d897` |
| V77 | `waffle_pretrained_transfer_smoke_seed438_rand41665_20261127_five_episodes(1).mp4` | `5ffa865ddce71cae309700d5fb6dcd9ff745039f9312ffdbb58f17d5ec9343bd` |
| V78 | `waffle_safe_clearance_gpu0_ppo_10k_seed427_20261127_five_episodes(1).mp4` | `7beccb5fb23816f45f5fc5d31d349cb1ada09a6cde582e2a7c72866cccc8e90c` |
| V79 | `waffle_safe_clearance_gpu0_ppo_10k_seed429_20261127_five_episodes(1).mp4` | `1bde4c2aa558af1edfc1e4ba280750eac3c3db0d209a4cfc52d39ed23f8af0c9` |
| V80 | `waffle_safe_clearance_gpu0_ppo_10k_seed431_20261127_five_episodes(1).mp4` | `6a20923a3906039c35fac0ae94251312b4d0fa81dc485a1773c7994d41ea42de` |
| V81 | `waffle_safe_clearance_gpu0_ppo_10k_seed433_v3rep_20261127_five_episodes(1).mp4` | `24a15a41f982d36936b092f5f8d648b7210675268d08208664eb5066dc4675f8` |
| V82 | `waffle_safe_clearance_gpu0_ppo_seed437_v5_250k_b8_20261127_five_episodes(1).mp4` | `4f86cf15a482eca3a45445e51844d5fc82f16f307fbf112eb1612f8c36a446eb` |
| V83 | `waffle_safe_clearance_gpu0_ppo_seed437_v5_recovery1_20261127_five_episodes(1).mp4` | `1570d47acd4f252d5c6dbb83a7d005fa0db4bc6e3b8fa1bcc0071b620245fc36` |
| V84 | `waffle_safe_clearance_gpu1_ppo_10k_seed428_20261127_five_episodes(1).mp4` | `edb01e48824ab13c96a6bba137db78fcb234a89fc1cbc9085253107bc5fd7654` |
| V85 | `waffle_safe_clearance_gpu1_ppo_10k_seed430_20261127_five_episodes(1).mp4` | `1b218b27e2e75a51c371d0d813f3cc01cc6fc664c9139385d3e419b5ac7d3a76` |
| V86 | `waffle_safe_clearance_gpu1_ppo_10k_seed432_20261127_five_episodes(1).mp4` | `0789af4d591c261887dddf833c695d02f0f8d8073ddabb5b4c3d8894125ab4d5` |
| V87 | `waffle_safe_clearance_gpu1_ppo_10k_seed434_v3rep_20261127_five_episodes(1).mp4` | `af109021df64833ddb9738acdcd19d29aa4da81c3dfbf51af4e5b52e0a5cfdd8` |
| V88 | `waffle_safe_clearance_gpu1_ppo_10k_seed435_v3rep_25k_20261127_five_episodes(1).mp4` | `82b85b16a3895cee49c03bfb55dbe410f3d178b9f96e58994e8fff2ad7f9ae4b` |
| V89 | `waffle_safe_clearance_gpu1_ppo_250k_seed436_v5_20261127_five_episodes(1).mp4` | `1ef975fe8dde7b4d9b830af2cf36efdd0b8a2824b073a6f28a0f7563d8d32214` |
| V90 | `waffle_safe_clearance_gpu1_ppo_seed436_v5_250k_b16_20261127_five_episodes(1).mp4` | `8220fe73d574c2f10a3ac0299479ca2ea228d52f7779c0e3909f1a705cf5a9a5` |
| V91 | `waffle_safe_clearance_gpu1_ppo_seed436_v5_recovery1_20261127_five_episodes(1).mp4` | `31b10ccab4f648aec14a1e5d872250e47101e208aba83de655d5ecc1a96b7ecf` |

**Updated inventory:** 117 received MP4 files, 91 unique hashes, 26 duplicate uploads, 251 episode depictions after removing file duplicates (246 after the five previously verified SARL concat overlaps); 161 Collision, 49 Timeout, 41 ReachGoal before the concat-overlap removal. No change to the 25 issue categories. Further episode-level overlap is unresolved.

### 9.2 Remaining rendered-center measurements: V86–V91

All 1,772 rendered frames across these six previously reviewed videos were decoded for this supplemental pass (5 fps). The four episode boundaries in each file were identified from changes in the title strip and checked against the declared episode durations. A blue-fill threshold and largest connected component on a two-pixel subsampling grid estimated the robot center in a fixed 718-pixel-wide plot; the green goal center was estimated from the first frame of each episode. Path length uses median-smoothed centers sampled every five frames plus the endpoint. Values are percent of plot width, not meters. This pass uses a slightly different segmentation/subsampling method than Section 8.4 and should not be treated as identically calibrated. No missing robot center detections were found. The center-to-goal distance is not clearance or distance to the arrival boundary.

| Episode | Frames | Net displacement (%) | Max displacement (%) | Approx. path (%) | Mid-to-end displacement (%) | Initial goal distance (%) | Final goal distance (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| V86 E1 | 93 | 15.41 | 15.41 | 15.48 | 7.53 | 20.08 | 5.07 |
| V86 E2 | 37 | 5.29 | 5.29 | 5.34 | 2.87 | 28.16 | 23.05 |
| V86 E3 | 179 | 24.14 | 24.14 | 24.25 | 14.13 | 28.14 | 5.24 |
| V86 E4 | 114 | 17.49 | 17.49 | 17.58 | 9.33 | 22.13 | 5.07 |
| V86 E5 | 146 | 23.61 | 23.61 | 23.70 | 12.39 | 28.14 | 4.98 |
| V87 E1 | 78 | 15.41 | 15.41 | 15.44 | 7.68 | 20.07 | 5.00 |
| V87 E2 | 36 | 6.28 | 6.28 | 6.30 | 3.56 | 28.16 | 22.07 |
| V87 E3 | 154 | 23.96 | 23.96 | 24.08 | 13.55 | 28.14 | 5.11 |
| V87 E4 | 102 | 17.60 | 17.60 | 17.67 | 9.75 | 22.13 | 4.84 |
| V87 E5 | 131 | 23.62 | 23.62 | 23.70 | 12.56 | 28.14 | 4.85 |
| V88 E1 | 99 | 15.11 | 15.11 | 15.16 | 7.38 | 20.07 | 5.28 |
| V88 E2 | 37 | 5.12 | 5.12 | 5.15 | 2.99 | 28.16 | 23.18 |
| V88 E3 | 193 | 24.01 | 24.01 | 24.12 | 14.00 | 28.14 | 5.16 |
| V88 E4 | 121 | 17.51 | 17.51 | 17.59 | 9.64 | 22.13 | 4.99 |
| V88 E5 | 156 | 22.93 | 22.93 | 23.06 | 12.14 | 28.14 | 5.51 |
| V89 E1 | 4 | 0.31 | 0.31 | 0.31 | 0.20 | 21.27 | 20.97 |
| V89 E2 | 7 | 0.58 | 0.58 | 0.58 | 0.29 | 18.57 | 17.99 |
| V89 E3 | 7 | 0.09 | 0.09 | 0.09 | 0.00 | 22.21 | 22.12 |
| V89 E4 | 6 | 0.11 | 0.11 | 0.11 | 0.00 | 20.58 | 20.47 |
| V89 E5 | 8 | 1.01 | 1.01 | 1.02 | 0.59 | 27.25 | 26.25 |
| V90 E1 | 4 | 0.30 | 0.30 | 0.30 | 0.19 | 21.27 | 20.98 |
| V90 E2 | 7 | 0.69 | 0.69 | 0.70 | 0.40 | 18.57 | 17.87 |
| V90 E3 | 7 | 0.09 | 0.09 | 0.09 | 0.00 | 22.21 | 22.12 |
| V90 E4 | 6 | 0.11 | 0.11 | 0.11 | 0.00 | 20.58 | 20.47 |
| V90 E5 | 8 | 1.01 | 1.01 | 1.01 | 0.57 | 27.26 | 26.25 |
| V91 E1 | 4 | 0.45 | 0.45 | 0.45 | 0.15 | 21.27 | 20.82 |
| V91 E2 | 7 | 1.83 | 1.83 | 1.84 | 1.12 | 18.57 | 16.74 |
| V91 E3 | 7 | 0.09 | 0.09 | 0.09 | 0.00 | 22.21 | 22.12 |
| V91 E4 | 6 | 0.11 | 0.11 | 0.11 | 0.00 | 20.58 | 20.47 |
| V91 E5 | 8 | 2.18 | 2.18 | 2.18 | 1.03 | 27.26 | 25.10 |

**Interpretation:** V86–V88 E2 end in collisions after only 5.12–6.28% plot-width net travel, with substantial residual center-to-goal distance (22.07–23.18%). In contrast, their successful episodes generally follow direct paths and stop around 4.84–5.28% plot width from the initial goal center. V88 E5 collides near the goal (5.51% plot-width residual); proximity alone is not successful navigation. V89–V91 all collide after minimal translation (0.09–2.18% plot-width net travel); even the recovery variant retains the immediate-contact failure. The evidence reinforces I09/I10/I11/I12/I20, rather than establishing any new issue or root cause.

### 9.3 SARL-specific timeout interpretation (V01 and standalone copies)

All five LM-SARL episode-2000 episodes time out at 119.2 s. The earlier visual review identifies E1/E4/E5 as largely stalled after an initial movement, E2 as a substantial lateral deviation despite continued movement, and E3 as sustained but very slow goal-directed progress (~4.6 m reduction in goal distance from an initial 8 m; ~3.4 m remaining, ~0.039 m/s effective progress). Only E3 is a plausible horizon-extension candidate on this evidence; the other four need policy/control investigation. These are approximate image-derived observations, not command or odometry telemetry. Do not generalize the SARL pattern from the separate Waffle PPO timeout population.

### 9.4 Current audit limitations

The previously incomplete fifth-batch rendered-center tracking is now covered for V72–V91 (100 episodes), but continuous manual full-frame behavioral certification across all 91 unique files, independent-rollout deduplication, actual velocities/commands, physical clearances, contact identity and causal diagnosis remain incomplete. No issues closed.

## 10. Implementation audit addendum — Waffle Pi hardware fidelity

**Scope:** Source/configuration audit for the SARL Waffle Pi training path in Arena ROSNav Flatland and Gazebo Harmonic. This does not claim physical TurtleBot3 Waffle Pi commissioning.

- Both cross-product launch paths set the policy preferred speed and command ceiling to **0.2 m/s**. Arena Flatland takes that configured simulation cap directly. Gazebo uses the explicit `--waffle-simulation-speed-override`; the separate onboard safety path remains capped at **0.1 m/s** until it has a supervised measured commissioning record. Neither 0.1 nor nominal 0.26 m/s is claimed as measured hardware performance.
- The training manifest previously called the 0.1 m/s software guard a “commissioned” hardware speed and recorded only Gazebo's override. It now records nominal hardware maximum, onboard software safety cap, the absence of physical speed verification, Gazebo CLI override, and the fact that both simulator paths bypass the onboard cap. The existing 0.2 m/s training values and cross-product dimensions are unchanged.
- The Gazebo worker uses the pinned TurtleBot3 Waffle Pi SDF and wheel values (0.033 m radius, 0.287 m separation). The separate onboard conversion uses the same nominal wheel geometry; defaults remain explicitly provisional. Arena uses its pinned Waffle Pi model. Neither renderer's geometry is evidence of measured floor traction, wheel slip, motor response, firmware, sensor noise, or physical braking.
- `waffle_fidelity_v1` examples remain marked `illustrative`. The `--waffle-require-measured` path rejects illustrative profiles and requires hardware identifiers and a measurement record; motor/sensor fidelity remains an approximation (planar dynamics, no scan deskew or firmware model). The ROS safety gate defaults to diagnostic output and refuses motor output without a separate supervised commissioning record and watchdog test.
- No physical Waffle Pi was available for encoder, speed, turn-rate, braking-distance, scan/extrinsic, floor/slip, firmware-watchdog, or commanded-versus-realized-motion measurements. Consequently hardware fidelity is **source-audited, not empirically commissioned**; do not promote the illustrative profile to measured or arm the gate on these results.
- Verification on the H100 Arena image at commit `2824a1c`: `tests/test_sarl_backend_regression.py` passed, including Flatland and Gazebo fixtures, speed-cap behavior, training provenance, and the new synced-checkout import path. `unittest discover` passed 4 fidelity tests and 4 hardware tests. These are software regressions, not physical tests. The runner fixture was updated to provide the scan geometry/state now required by the current SARL observation adapter.
- The point-9 source/provenance correction and regression fixtures were pushed to GitHub and synced to the isolated H100 worktree. No training or physical robot command was started. Status: **software audit complete; physical fidelity verification remains open pending measured Waffle Pi data and supervised commissioning**.

## H100 S97 — matched Flatland teacher forecast and execution study

Four fixed validation cases (circle-crossing plus two static-block orientations) were run at each existing 5/10/15 m² × 0.25/0.50 m/s cell under both 0.5 s and 2.0 s scripted-teacher horizons. The same generated case geometry was confirmed by hash within each horizon pair. The configured constraints remained five 0.30 m people, 0.20 m/s Waffle command cap, 0.5 s policy interval and the existing 50 s probe limit. This was 48 expert-controlled diagnostic episodes, not training or learned-policy evaluation.

- The 0.5 s teacher reached the goal in 0/24 episodes; the 2.0 s teacher reached it in 1/24. The other 47 episodes collided. This small deterministic case set does not establish a general performance advantage and does not justify changing the production horizon.
- From observed human tracks matched to the known Tween2 yoyo route (only matches with ≤0.30 m current-position residual retained), mean future-position errors for 0.5 s vs 2.0 s forecasts were: 5 m²/0.25 m/s 0.192/0.500 m; 5/0.50 0.306/0.962 m; 10/0.25 0.171/0.400 m; 10/0.50 0.247/0.778 m; 15/0.25 0.155/0.345 m; 15/0.50 0.219/0.612 m. The 2.0 s forecast was worse in every cell. Near yoyo turns, retained 2.0 s errors ranged 0.178–0.883 m, with small per-cell turn-window sample counts (2–38).
- The 0.5 s and 2.0 s experts selected different commands in 23.6–58.9% of the recorded same-state comparisons. Therefore this mechanism can alter Flatland imitation labels. The simulator's actual human speed and yoyo route configuration were correctly supplied; the discrepancy is the teacher's constant-velocity forecast of a reversing actor.
- The study ran in the pinned H100 Arena image on host CPU because Podman did not expose CUDA; GPU0 remained idle and GPU1's unrelated job was untouched. An initial CPU replay with 0.29 s scan age was rejected by the existing 0.20 s freshness guard and excluded; all six final cells completed without a freshness rejection. This is not GPU timing certification.
- Detailed logs and limitations are recorded in `research/sarl_audit_20261203/ISSUE_LEDGER.md`, S97. The reproducible diagnostic is `research/sarl_audit_20261203/flatland_teacher_horizon_study.py`. **Disposition:** I26 is supported; a turn-aware predictor is the next candidate change, but no training-target change is made from this limited teacher-only sample. Item 6 remains open pending that ablation and learned-policy validation.

## H100 S98 — held-out evaluation and multi-seed verification

- `tests/test_sarl_heldout_banks.py` passed in the current H100 Arena image: it generated 100 validation and 1,000 held-out cases, checked unique scenario signatures/IDs, verified held-out seeds 1000–1999 and training seed 2000, and checked exact case-index forwarding.
- `tests/test_sarl_resume_entrypoint.py` passed its mocked final-output path, including two disjoint 500-case banks, 1,000 unique IDs/seeds and a completed result manifest. `tests/test_sarl_sweep_launcher.py` passed all five tests.
- A current launcher dry run verified **168 unique configurations** across both simulators, 5/10/15 m² rooms, 0.25/0.50 m/s people, seven episode limits and independent policy seeds 457/458. Each command's seed/configuration matched its run ID. No jobs were enqueued.
- No converged model, recovery checkpoint or `heldout_test.json` exists in the current H100 run root or checkout. The old checkpoints had been purged; no trained-policy performance figures across held-out scenarios or policy seeds are available. Point 7's evaluation protocol is verified, but its empirical outcome remains incomplete pending trained independent seeds and their final 1,000-case reports. Do not treat mocked evaluation, the dry run, or teacher-controlled S97 as learned-policy evaluation.
