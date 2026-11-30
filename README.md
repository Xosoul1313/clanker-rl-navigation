# Clanker: Reinforcement-Learning Navigation for a Mecanum-Wheel Indoor Robot

A PPO navigation policy for **Clanker**, a four-wheel mecanum robot (Orange Pi 5B, Arduino Mega, LD06 LiDAR, OAK-D-Lite camera). It is trained in PyBullet through a 36-stage, three-phase curriculum that ends in a replica of a real two-room house with a **1.5 ft (0.46 m) gap** between a table and a wall. The robot itself is 0.39 m wide.

![Phase 3 policy driving through the gap](docs/figures/demo_phase3.gif)

*Final Phase 3 policy, deterministic actions: starting in room 1, crossing past furniture and passing between the round table and the wall to reach the goal.*

> **Status:** simulation results. The robot hardware is built; real-world testing of this policy is in progress.

## Results

Final Phase 3 model, **50 episodes per stage**, deterministic actions. A *pass* means the robot reached the goal with no more collisions than the stage allows.

| Stage | Setup | Pass | Reached goal | Collisions per episode |
|---|---|---|---|---|
| 7 | Real 1.5 ft gap, 1 obstacle, fixed start | **100%** | 100% | 0.04 |
| 13 | Gap + 8 obstacles, random start anywhere in room 1, 3 contacts allowed | 80% | 86% | 1.10 |
| 16 | Same, **0 contacts allowed** | 48% | 86% | 1.10 |
| 17 | Same, 0 contacts, 30% less time | 48% | 84% | 1.06 |

**Transfer to a different robot model.** The policy was trained on a fast "twist" drive model. Run unchanged on a second model with physically simulated 45° rollers (12 per wheel), it scored **98%** on stage 7 and **52%** on stage 16, with 86% reaching the goal. The policy isn't relying on quirks of the simpler drive model.

**Where the misses come from.** Holding everything else fixed:

| Stage | Obstacles | Start | Pass | Stuck |
|---|---|---|---|---|
| 8 | 3 | fixed | 94% | 4% |
| 10 | 8 | fixed | 82% | 14% |
| 12 | 8 | within 1.5 m | 78% | 12% |
| 13 | 8 | anywhere in room 1 | 80% | 10% |

The random start costs almost nothing. Dense clutter is what lowers the pass rate, mostly through episodes where the robot gets pinned. A scripted planner with full map knowledge passes about 6 of 8 zero-contact episodes at stages 16–17, so some 8-obstacle layouts are very tight even for an oracle.

Each phase's graduation gate: ≥60% pass over the last 20 episodes, three rounds in a row (≥70% on the final zero-collision "challenge" stage).

| Phase | Stages | Result | Steps | Wall time* |
|---|---|---|---|---|
| 1. Driving and doorways | 10 | Graduated (70% zero-collision) | 20.0M | 3.8 h |
| 2. Furniture avoidance | 9 | Graduated (75% zero-collision) | 17.0M | 3.3 h |
| 3. Real-house replica | 17 | Stages 1–16 passed; stage 17 plateaued at ~50% | 40.0M | 9.8 h |

\* 18 parallel environments on a 20-core desktop CPU, about 1,260 simulation steps per second.

![Curriculum progress](docs/figures/curriculum_progress.png)

## How it works

### Robot and control loop
| | |
|---|---|
| Compute | Orange Pi 5B runs the policy at 20 Hz |
| Drive | 4 × 65 mm mecanum wheels with encoders, each on its own motor channel; Arduino Mega does the wheel mixing and PID |
| Sensors | LD06 360° LiDAR (navigation), OAK-D-Lite with a fine-tuned 15-class YOLOv8n (picks navigation goals at ~1 Hz; kept out of the policy's inputs) |
| Geometry | wheelbase 0.145 m, track width 0.358 m, footprint 0.31 × 0.39 m |

### Observation (16 numbers) → action (3 numbers)
- **In:** forward, sideways and turn speed from the wheel encoders; heading error and distance to the current waypoint; the nearest LiDAR return in each of 8 sectors (up to 3 m); and the previous action.
- **Out:** turn rate, forward speed and sideways (strafe) speed, each in [−1, 1]. `mecanum_command_v9.py` scales them to 2.07 rad/s and 0.52 m/s and scales all three down together if any wheel would exceed its limit. The robot uses the same file, so sim and hardware share one conversion.

Every input is relative to the robot, so the same network works from any start pose. Waypoints come from outside the policy (a planner or hand-placed route).

### Simulation
- **Two drive models.** The default *twist* model reproduces the robot's command path: mecanum mixing with the measured geometry, wheel-limit desaturation, randomized motor lag, wheel mismatch and strafe slip, and traction-limited force on the chassis. The *rollers* model uses physical 45° rollers and is used only for evaluation.
- **Domain randomization:** mass 7.5–11 kg, friction, motor lag 0.06–0.15 s, strafe efficiency 0.75–0.95, LiDAR noise and dropout, sensor noise, one-step action latency.
- **Reward:** progress along the *shortest path* around walls and obstacles (a cached Dijkstra field), a small heading term, −1 per step in contact plus −2 per new contact, small smoothness and front-clearance terms, and a time penalty.

### Training (Stable-Baselines3 PPO)
- **Bounded actions:** a custom policy (`TanhMeanPolicy`) passes the mean through `tanh` so it can't drift past ±1. Entropy bonus 0, action noise starts at 0.6 and is clamped to [0.05, 0.70] before every rollout.
- **Transfer between phases:** each phase starts from the previous phase's model and its observation normalization, with noise reset to 0.35 and 2 rounds of critic-only warm-up.
- **Curriculum:**

| Phase | World | What gets harder |
|---|---|---|
| 1 | 8 × 8 m, four rooms, lap through waypoints | 1 → 4 rooms; doors 1.20 → 0.62 m; collision allowance 3 → 0 |
| 2 | Same house, doors 0.62 m, 0–3 furniture items per room | Chair and table legs thin from 3× to real width; allowance 3 → 0 |
| 3 | Replica of a real two-room house | Gap 3.0 → 1.5 ft; obstacles 1 → 8; start fixed → anywhere; allowance 3 → 0 |

## What went wrong and how it was fixed

An earlier version (v8f) stalled at the 1.5 ft gap: it reached the goal every time but kept scraping the furniture. Three causes, all traced back to Phase 1:

1. **Exploration noise grew without bound** (to a standard deviation of ~27 on a [−1, 1] action). Noise beyond the action clip cost nothing, and two penalty terms rewarded pinning the controls at full. The policy drove bang-bang: full turn or full speed in ~95% of steps.
2. **The simulated robot couldn't strafe.** A pure sideways command moved it 0.008 m/s; the real robot strafes at ~0.4 m/s.
3. **The robot model was the wrong size,** 4.6 cm narrower than measured. At the gap that's most of the clearance.

The fix was a restart from Phase 1 with a bounded policy, a corrected drive model and measured geometry. Full write-up with evidence: **[docs/diagnosis.md](docs/diagnosis.md)**.

![Action noise in v9](docs/figures/v9_action_noise.png)

## Repository layout

```
clanker_v9/                   simulation, training and evaluation code
  mecanum_command_v9.py       robot geometry + action-to-velocity conversion (also used on the robot)
  policy_v9.py                TanhMeanPolicy (needed to load the models)
  clanker_core_v9.py          shared robot, drive models, LiDAR, observation, reward
  house_env_v9_p1/p2/p3.py    the three curriculum environments
  sb3_trainer_v9.py           one trainer for all phases, plus --demo
  eval_v9.py                  per-stage evaluation (--drive rollers for the transfer test)
  feasibility_v9.py           scripted planner that checks every stage is passable
  drive_check_v9.py           prints or shows how the simulated robot moves
  make_robot_urdf_v9.py       generates both URDFs from the measured geometry
  robot_v9.urdf, robot_v9_rollers.urdf
models/                       final model per phase (.zip + matching _vecnorm.npz)
results/                      per-round training metrics for each phase (CSV)
docs/                         diagnosis write-up, version history, figures
```

## Run it

```bash
pip install -r requirements.txt
cd clanker_v9

python drive_check_v9.py --gui                       # watch the simulated robot drive and strafe

# evaluate the included Phase 3 model
python eval_v9.py --phase 3 --model ../models/phase3_final.zip --stages 7 13 16 --episodes 20
python eval_v9.py --phase 3 --model ../models/phase3_final.zip --stages 7 16 --drive rollers

# watch it (opens a PyBullet window)
python sb3_trainer_v9.py --phase 3 --demo --model ../models/phase3_final.zip --stage 16

# train from scratch (each phase loads the previous one from ./v9_logs automatically)
python sb3_trainer_v9.py --phase 1 --train
python sb3_trainer_v9.py --phase 2 --train
python sb3_trainer_v9.py --phase 3 --train
tensorboard --logdir v9_logs
```

Each model's `.zip` must sit next to its `_vecnorm.npz` with the same base name. The `.zip` holds the network; the `.npz` holds the observation normalization it was trained with.

## Limitations

- **Simulation only so far.** Wheel-odometry drift, real LiDAR behavior and the true top speed may differ from the simulator.
- **Zero-contact success in dense clutter is ~50%.** The main failure is getting pinned (~10% of episodes).
- **A local driver, not a planner.** The policy follows waypoints it is given and has no map or memory.
- **Phase 3 layout coordinates** for the table, entry and goal are approximate, not surveyed.
- **One training seed.** Results come from a single run per phase.

## Next steps

1. Run the Phase 3 policy on the robot and measure gap success over repeated trials.
2. Calibrate the drive model (top speed, strafe slip, motor lag) to hardware measurements.
3. Test on unseen floor plans to measure generalization before training on more varied layouts.
4. Research direction: replace the MLP feature extractor with a sparse network derived from the fruit-fly heading circuit (the ellipsoid-body ring attractor) and compare against this baseline.

## Version history

v9 is a restart after eight earlier iterations: a from-scratch PyTorch PPO with population-based training, differential drive, then mecanum drive, then the furniture and real-house phases. See [docs/HISTORY.md](docs/HISTORY.md).

## Acknowledgements

PPO model was built and developed by Ahmad Ammar with help from Claude (Anthropic) as a coding and debugging assistant.
Hardware co-designed and built with a electrical engineering major Melvino Roxas and Applied Mathematics and Computer Science Major Ahmad Ammar. 
