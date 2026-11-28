# Why v8f stalled at the 1.5 ft gap, and what v9 changed

## The symptom

The v8f Phase 3 run (40M steps, 7.1 h) stopped advancing at **stage 6**, the first stage with the real 1.5 ft gap. Looking at the stage's statistics showed something odd: the robot **reached the goal and used the gap in 100% of episodes**. It failed only on contacts, averaging 4–6 per episode against an allowance of 3. In the videos it made little use of the mecanum wheels' ability to slide sideways.

![v8f Phase 3 learning curve](figures/before_v8f_phase3_learning_curve.png)

*v8f, Phase 3. Top: episode reward, colored by stage, never passes stage 6. Bottom: the policy's action noise (standard deviation) climbs from ~1.2 to ~27 on an action range of [−1, 1]. The steadily falling "Loss" curve looks like learning, but it is the growing entropy bonus.*

## The investigation

1. **Inspected the action distribution of the Phase 2 checkpoint** that Phase 3 started from. Its noise was already 1.15 / 1.47 / 1.17 (turn / forward / strafe), wider than the whole action range. The *mean* turn and forward commands were beyond ±1 in 93–96% of steps.
2. **Drove the simulated robot with fixed commands** (`drive_check_v9.py` is the later version of this probe). A pure strafe command produced **0.008 m/s** of sideways motion. Driving straight, the robot slid sideways at 4–8 cm/s.
3. **Compared the simulated robot with new measurements** of the real one.
4. **Wrote a scripted planner** (`feasibility_v9.py`: A* on an inflated grid, then leg-by-leg path following with strafing) and ran it through the same environments with all randomization on, to separate "impossible stage" from "policy problem".

## Root causes

### 1. Exploration noise grew without bound, and the reward paid for bang-bang control
PPO samples actions from a Gaussian, and the environment clips them to [−1, 1]. With an entropy bonus (0.01–0.02), widening the Gaussian raises the objective. Any noise beyond the clip costs nothing, because it never changes what the robot does, so the standard deviation drifted upward for the whole run.

Two reward terms made it worse. The smoothness and turn-reversal penalties were computed on the *sampled* (noisy) action. Pinning the mean at ±1 puts most samples past the clip, which hides the noise from those penalties. The cheapest policy was to sit at full lock.

**Check:** a fresh Phase 1 run with those two penalties still in collapsed into a constant full spin, full reverse and full strafe (all outputs ±0.99) within 64 rounds. Without them, it cleared stage 1 by round 47 with 0–2% saturation.

### 2. The simulated robot could not strafe
The wheels were plain cylinders, with anisotropic friction standing in for rollers. The policy had effectively learned to drive a skid-steer robot on ice and had learned that the strafe action was useless.

### 3. The robot model was the wrong size
New measurements (wheelbase 0.145 m, track 0.358 m) make the robot **0.388 m wide**, against 0.342 m in the model. At a 0.457 m gap that leaves **3.4 cm per side driving forward**, or 7.6 cm per side if it strafes through sideways. Without a working strafe, the second option didn't exist.

### Smaller problems found along the way
- **The progress reward pulled the robot into walls.** It used straight-line distance to the next waypoint, and in the four-room house that line ends in the wall between two doors.
- **No precision practice before the gap.** Phases 1–2 only had 1.2 m doors, and Phase 3 suddenly asked for 0.46 m.
- **Timeouts were invisible.** Every environment was reset at the start of each training round, so no episode longer than 2,048 steps was ever recorded.
- **Per-step contact penalty vs. per-event gate.** The gate counts contact *events*, but the reward only charged per step in contact, so a one-step graze was cheap.
- **Action scaling differed between phases,** so a policy moving from one phase to the next saw different robot speeds.

All three main causes go back to Phase 1, so fine-tuning the old models would have carried them forward. v9 restarts from Phase 1.

## What v9 changed

| Problem | Change |
|---|---|
| Unbounded noise | Entropy bonus 0; noise clamped to [0.05, 0.70] before every rollout; mean action passed through `tanh` (`policy_v9.TanhMeanPolicy`) |
| Reward favored full lock | Turn-reversal penalty removed; smoothness penalty 0.05 → 0.01; progress weight 2.5 → 5 |
| No strafe | New drive model: mecanum mixing from measured geometry, wheel-limit desaturation, motor lag, wheel mismatch, strafe slip, traction-limited force. A second model with physical 45° rollers for evaluation only |
| Wrong size | Geometry in one file (`mecanum_command_v9.py`), shared by the simulator, the URDF generator and the robot |
| Straight-line progress | Progress measured along the shortest path (Dijkstra field over the occupancy grid) |
| No precision practice | Phase 1 doors narrow from 1.20 to 0.62 m; an extra 1.625 ft gap step in Phase 3 |
| Hidden timeouts | Environments reset only when the stage changes |
| Cheap grazes | −2 per new contact on top of −1 per step in contact |

Before training, the scripted planner confirmed every stage was passable: 12/12 in Phase 1, 9/9 in Phase 2, 20/20 at the real gap, and 6/8 at the zero-contact stages 16–17.

## Outcome

![v9 action noise](figures/v9_action_noise.png)

- Action noise stayed between 0.05 and 0.61 across all 77M steps of training (the clamp is 0.05–0.70).
- The turn command was saturated in **0%** of steps at the end of every phase (v8f: ~95%), and the policy uses strafe heavily (mean |strafe| command 0.62–0.83).
- Phases 1 and 2 graduated. Phase 3 passed all 16 regular stages, including zero contacts with the real gap, 8 obstacles and a random start. The final challenge stage plateaued at about 50%.
- On the real gap with light clutter the final policy passes **100%** of 50 episodes (98% on the roller model it never trained on).

## Lessons

- **Check what the policy actually outputs, not just its reward.** The falling loss curve hid the problem; the action statistics showed it immediately. The trainer now prints noise, saturation and strafe use every round.
- **Test the simulator before training on it.** A few fixed commands would have exposed the missing strafe on day one.
- **A scripted oracle separates environment bugs from learning problems.** If a planner with full map knowledge can't pass a stage, more training won't help.
- **Penalties computed on sampled actions interact with action clipping.** Compute them on the action the robot actually executes, or bound the mean.
