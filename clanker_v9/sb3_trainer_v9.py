"""
sb3_trainer_v9.py -- one trainer for all three v9 phases.

    python sb3_trainer_v9.py --phase 1 --train                 # from scratch
    python sb3_trainer_v9.py --phase 2 --train                 # finds Phase 1's best automatically
    python sb3_trainer_v9.py --phase 3 --train --source <path> # or name the source yourself
    python sb3_trainer_v9.py --phase 3 --demo --model <path> --stage 7

WHAT IS FIXED HERE (the reason the v8f run stalled at stage 6):

  ACTION NOISE BLEW UP. SB3's PPO samples actions from a Gaussian and
  the env clips them to [-1, 1]. With an entropy bonus (ent_coef 0.01 in
  Phases 1-2, 0.02 in Phase 3) the noise std keeps growing, because
  noise beyond the clip limit costs nothing. Measured:
     end of Phase 2:  std 1.15 / 1.47 / 1.17   (already wider than +-1)
     end of Phase 3:  std ~27                  (the "Action Std" curve)
  To keep control the network pushed its mean actions far past +-1:
  the Phase-2 policy commands full turn / full speed in about 95 % of
  steps. That is a bang-bang controller. It can find the goal (100 %
  solve) but it cannot steer finely through a 3-6 cm clearance, so it
  scraped 4-6 times per episode and never met the budget of 3.

  v9:  ent_coef = 0, initial std 0.6, std clamped to [STD_MIN, STD_MAX]
       = [0.05, 0.7] before every rollout, and the mean action is
       tanh-bounded (policy_v9.TanhMeanPolicy) so it can't drift past
       the limit. Each round prints the std and the "saturation" (share
       of mean actions beyond +-0.95) so a relapse is visible at once.

Other changes vs sb3_house_trainer_v8f_transfer_finetune.py:
  * one script, --phase 1/2/3; Phase 2/3 auto-load the previous phase's
    best model (GRADUATED > STAGE_SOLVED) and its VecNormalize stats;
  * curriculum stats + std + saturation + strafe use go to TensorBoard;
  * only the last KEEP_LAST checkpoints are kept (plus every 50th round);
  * --drive rollers trains/evaluates on the physical-roller robot.

Kept from v8f: window(20)/60 %/3-round gate, critic warm-up on transfer,
VecNormalize count saved and restored, per-round "main failure" line,
resume via checkpoint _meta.json.
"""

import argparse
import csv
import functools
import glob
import json
import os
import random
import sys
import time

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
try:   # SB3 >= 2.6: picklable schedule classes (no cross-Python-version load warnings)
    from stable_baselines3.common.utils import FloatSchedule as _Sched
except ImportError:
    from stable_baselines3.common.utils import get_schedule_fn as _Sched
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from policy_v9 import TanhMeanPolicy

try:
    import tensorboard  # noqa: F401
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
ENVS = 18                      # parallel PyBullet workers (20-core PC); --envs 8 on Colab
N_STEPS = 1024
OBS_CLIP = 10.0
NET_ARCH = dict(pi=[256, 256], vf=[256, 256])

PHASE_DEFAULTS = {
    #        lr     clip  epochs  timesteps
    1: dict(lr=3e-4, clip=0.2, n_epochs=10, timesteps=30_000_000),
    2: dict(lr=1e-4, clip=0.1, n_epochs=5, timesteps=30_000_000),
    3: dict(lr=1e-4, clip=0.1, n_epochs=5, timesteps=40_000_000),
}
ENT_COEF = 0.0                 # was 0.01 / 0.02 -- the cause of the std blow-up
TARGET_KL = 0.03               # stop an update early if the policy moves too far
LOG_STD_INIT = -0.5            # std 0.61 at the start of Phase 1
STD_MIN, STD_MAX = 0.05, 0.70  # clamp, applied before every rollout
TRANSFER_STD = 0.35            # std reset when Phase 2/3 starts from a previous phase
VALUE_WARMUP_ROUNDS = 2        # transfer only: train the critic alone first
VECNORM_PRIOR_COUNT = 200_000  # weight of carried-over obs stats

STAGE_ADVANCE_WINDOW = 20
STAGE_ADVANCE_THRESHOLD = 0.60
CHALLENGE_ADVANCE_THRESHOLD = 0.70
STREAK_REQUIRED = 3
STALL_HINT_ROUNDS = 40
SAT_LEVEL = 0.95               # a mean action beyond this counts as "saturated"
SAT_WARN = 0.60                # warn when the turn command is saturated this often
KEEP_LAST = 20                 # round checkpoints kept on disk (+ every 50th)

LOG_ROOT = "./v9_logs"
VIDEO_DIR = "./v9_videos"


def env_class(phase):
    if phase == 1:
        from house_env_v9_p1 import HouseEnvP1
        return HouseEnvP1
    if phase == 2:
        from house_env_v9_p2 import HouseEnvP2
        return HouseEnvP2
    from house_env_v9_p3 import HouseEnvP3
    return HouseEnvP3


def make_env(phase, drive):
    return Monitor(env_class(phase)(render_mode=None, stage=1, drive=drive))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------
# VecNormalize stats
# ---------------------------------------------------------------------
def save_vecnorm(path, venv):
    np.savez(path, mean=venv.obs_rms.mean, var=venv.obs_rms.var, count=venv.obs_rms.count,
             clip=OBS_CLIP)


def load_vecnorm(path, venv, prior_count=None):
    d = np.load(path)
    venv.obs_rms.mean = d["mean"].astype(np.float64)
    venv.obs_rms.var = d["var"].astype(np.float64)
    count = float(d["count"]) if "count" in d.files else 1e6
    venv.obs_rms.count = min(count, prior_count) if prior_count else count
    return venv.obs_rms.count


# ---------------------------------------------------------------------
# Callback: episode records + std clamp
# ---------------------------------------------------------------------
class RecorderV9(BaseCallback):
    def __init__(self):
        super().__init__()
        self.timesteps, self.rewards, self.lengths = [], [], []
        self.stages, self.solves, self.collisions = [], [], []
        self.timeouts, self.stucks, self.gaps, self.progress = [], [], [], []

    def _on_rollout_start(self):
        ls = self.model.policy.log_std
        with torch.no_grad():
            ls.clamp_(float(np.log(STD_MIN)), float(np.log(STD_MAX)))

    def _on_step(self):
        for info in self.locals.get("infos", []):
            ep = info.get("episode")
            if ep is None:
                continue
            self.timesteps.append(self.model.num_timesteps)
            self.rewards.append(float(ep["r"]))
            self.lengths.append(int(ep["l"]))
            self.stages.append(info.get("stage", 1))
            solved = bool(info.get("stage_solved", False))
            self.solves.append(solved)
            self.collisions.append(int(info.get("collisions", 0)))
            self.timeouts.append(bool(info.get("timeout", False)))
            self.stucks.append(bool(info.get("stuck", False)))
            self.gaps.append(bool(info.get("gap_used", False)))
            rl = max(1, int(info.get("route_len", 1)))
            self.progress.append(1.0 if solved else min(1.0, int(info.get("rooms_cleared", 0)) / rl))
        return True


def set_actor_trainable(model, trainable):
    pol = model.policy
    for mod in (pol.mlp_extractor.policy_net, pol.action_net):
        for prm in mod.parameters():
            prm.requires_grad_(trainable)
    pol.log_std.requires_grad_(trainable)


def action_diagnostics(model):
    """std per action dim, share of MEAN actions beyond +-SAT_LEVEL (saturation),
    and how much the policy actually uses each axis -- from the last rollout."""
    std = np.exp(model.policy.log_std.detach().cpu().numpy())
    buf = model.rollout_buffer
    obs = buf.observations.reshape(-1, buf.observations.shape[-1])
    idx = np.random.default_rng(0).choice(len(obs), size=min(4096, len(obs)), replace=False)
    with torch.no_grad():
        dist = model.policy.get_distribution(torch.as_tensor(obs[idx], dtype=torch.float32))
        mu = dist.distribution.mean.cpu().numpy()
    sat = (np.abs(mu) > SAT_LEVEL).mean(axis=0)
    acts = np.clip(buf.actions.reshape(-1, 3), -1, 1)
    use = np.abs(acts).mean(axis=0)
    return std, sat, use


# ---------------------------------------------------------------------
# The single trained model + its curriculum state
# ---------------------------------------------------------------------
class Learner:
    def __init__(self, venv, log_dir, phase, cfg, curriculum, max_stage, challenge_stage):
        self.venv, self.phase = venv, phase
        self.curriculum, self.max_stage, self.challenge_stage = curriculum, max_stage, challenge_stage
        self.lr, self.clip = cfg["lr"], cfg["clip"]
        self.stage = 1
        self.mastered_max_stage = False
        self.stage_streak = 0
        self.graduated = False
        self.rounds_at_stage = 0
        self._env_stage = None
        self.model = PPO(
            TanhMeanPolicy, venv, learning_rate=self.lr, n_steps=N_STEPS,
            batch_size=N_STEPS * venv.num_envs // 8, gamma=0.99, gae_lambda=0.95,
            ent_coef=ENT_COEF, clip_range=self.clip, vf_coef=0.5, max_grad_norm=0.5,
            n_epochs=cfg["n_epochs"], target_kl=TARGET_KL,
            policy_kwargs=dict(net_arch=NET_ARCH, log_std_init=LOG_STD_INIT),
            verbose=0, tensorboard_log=(log_dir if TENSORBOARD_AVAILABLE else None))
        if TENSORBOARD_AVAILABLE:
            self.model.set_logger(configure(log_dir, ["tensorboard"]))
        self.rec = RecorderV9()
        self.stat_t, self.loss_hist, self.vloss_hist, self.std_hist = [], [], [], []
        self.last_window = {}

    def budget(self):
        return self.curriculum[self.stage]["budget"]

    def apply_hyperparams(self):
        self.model.learning_rate = self.lr
        self.model.lr_schedule = _Sched(self.lr)
        for g in self.model.policy.optimizer.param_groups:
            g["lr"] = self.lr
        self.model.clip_range = _Sched(self.clip)

    def train_until(self, target):
        if self.graduated or self.model.num_timesteps >= target:
            return
        if self._env_stage != self.stage:
            # Only when the stage changes: switch all envs and start fresh
            # episodes. (v6f-v8f reset every round, which cut every episode
            # longer than n_steps*2 steps -- those, incl. all timeouts, were
            # never recorded.)
            self.venv.env_method("set_stage", self.stage)
            self.model._last_obs = None
            self._env_stage = self.stage
        self.model.learn(total_timesteps=target - self.model.num_timesteps,
                         reset_num_timesteps=False, callback=self.rec, progress_bar=True)
        ntv = self.model.logger.name_to_value
        self.stat_t.append(self.model.num_timesteps)
        self.loss_hist.append(ntv.get("train/loss"))
        self.vloss_hist.append(ntv.get("train/value_loss"))
        self.std_hist.append(float(np.exp(self.model.policy.log_std.detach().cpu().numpy()).mean()))

    def window_stats(self):
        thr_stage = self.stage
        idxs = [i for i, s in enumerate(self.rec.stages) if s == thr_stage][-STAGE_ADVANCE_WINDOW:]
        if not idxs:
            self.last_window = dict(n=0)
            return self.last_window
        b = self.budget()
        r = self.rec
        mean = lambda xs: float(np.mean(xs))
        self.last_window = dict(
            n=len(idxs),
            pass_rate=mean([r.solves[i] and r.collisions[i] <= b for i in idxs]),
            solve_rate=mean([r.solves[i] for i in idxs]),
            mean_collisions=mean([r.collisions[i] for i in idxs]),
            over_budget_rate=mean([r.collisions[i] > b for i in idxs]),
            timeout_rate=mean([r.timeouts[i] for i in idxs]),
            stuck_rate=mean([r.stucks[i] for i in idxs]),
            gap_rate=mean([r.gaps[i] for i in idxs]),
            route_progress=mean([r.progress[i] for i in idxs]),
            mean_len=mean([r.lengths[i] for i in idxs]))
        return self.last_window

    def threshold(self):
        return CHALLENGE_ADVANCE_THRESHOLD if self.stage == self.challenge_stage else STAGE_ADVANCE_THRESHOLD

    def main_failure(self, sat):
        st = self.last_window
        if not st or st.get("n", 0) == 0:
            return "no finished episodes at this stage yet"
        if st["n"] < 5:
            return f"only {st['n']} episode(s) at this stage so far -- too few to judge"
        if st["pass_rate"] >= self.threshold():
            return "passing"
        if sat[0] > SAT_WARN:
            return (f"turn command saturated in {sat[0]:.0%} of states -- bang-bang steering; "
                    f"check std/ent settings")
        if st["solve_rate"] >= 0.6 and st["over_budget_rate"] > 0.3:
            return (f"solves the route but too many collisions (mean {st['mean_collisions']:.1f}, "
                    f"budget {self.budget()}) -- precision problem")
        if st["stuck_rate"] > 0.3:
            return "pinned against something (stuck truncations)"
        if st["timeout_rate"] > 0.3:
            return (f"running out of time; reaches {st['route_progress']:.0%} of the route on "
                    f"average -- navigation/exploration problem")
        return "mixed failures"

    def check_stage_advance(self):
        if self.graduated:
            return None
        st = self.window_stats()
        if st["n"] < STAGE_ADVANCE_WINDOW:
            return None
        if st["pass_rate"] < self.threshold():
            self.stage_streak = 0
            return None
        self.stage_streak += 1
        if self.stage_streak < STREAK_REQUIRED:
            return "progress"
        self.stage_streak = 0
        self.rounds_at_stage = 0
        if self.stage < self.max_stage:
            self.stage += 1
            return "advanced"
        if self.stage == self.max_stage and not self.mastered_max_stage:
            self.mastered_max_stage = True
            self.stage = self.challenge_stage
            return "mastered"
        if self.stage == self.challenge_stage:
            self.graduated = True
            return "graduated"
        return None


# ---------------------------------------------------------------------
# Source-model discovery for Phase 2 / 3
# ---------------------------------------------------------------------
def find_previous_phase_model(phase):
    prev = phase - 1
    for pattern in (f"clanker_v9_p{prev}_*CHALLENGE_GRADUATED*.zip", f"clanker_v9_p{prev}_*_SOLVED_*.zip"):
        hits = sorted(glob.glob(os.path.join(LOG_ROOT, pattern)), key=os.path.getmtime)
        if hits:
            return hits[-1][:-4]
    return None


def write_meta(path, L, round_idx, venv):
    with open(path, "w") as f:
        json.dump(dict(phase=L.phase, round=round_idx, stage=L.stage, stage_streak=L.stage_streak,
                       mastered_max_stage=L.mastered_max_stage, graduated=L.graduated,
                       num_timesteps=int(L.model.num_timesteps),
                       vecnorm_count=float(venv.obs_rms.count)), f, indent=1)


def prune_checkpoints(log_dir, round_idx):
    old = round_idx - KEEP_LAST
    if old > 0 and old % 50 != 0:
        for suffix in (".zip", "_vecnorm.npz", "_meta.json"):
            path = os.path.join(log_dir, f"checkpoint_round{old}{suffix}")
            if os.path.exists(path):
                os.remove(path)


# ---------------------------------------------------------------------
# Plot + videos
# ---------------------------------------------------------------------
def make_plot(trial_name, L, duration, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(9, 12))
    sc = ax[0].scatter(L.rec.timesteps, L.rec.rewards, c=L.rec.stages, cmap="viridis",
                       vmin=1, vmax=L.challenge_stage, s=8, alpha=0.7)
    fig.colorbar(sc, ax=ax[0]).set_label(f"Stage ({L.challenge_stage} = challenge)")
    ax[0].set_ylabel("Episode reward")
    ax[0].set_title(f"{trial_name}\nfinal stage {L.stage}{' -- GRADUATED' if L.graduated else ''}"
                    f" -- {duration / 3600:.1f}h")
    for a, ys, c, lab in ((ax[1], L.loss_hist, "tab:orange", "Loss"),
                          (ax[2], L.vloss_hist, "tab:red", "Value loss"),
                          (ax[3], L.std_hist, "tab:green", f"Action std (clamped {STD_MIN}-{STD_MAX})")):
        pts = [(t, y) for t, y in zip(L.stat_t, ys) if y is not None]
        if pts:
            a.plot([q[0] for q in pts], [q[1] for q in pts], color=c)
        a.set_ylabel(lab)
    for a in ax:
        a.grid(True)
    ax[3].set_xlabel("Timesteps")
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)
    return path


def record_video(act_fn, phase, stage, drive, path, mode, max_steps=3000, fps=20):
    try:
        import cv2
    except ImportError:
        print("  (opencv not installed -- skipping video)")
        return None
    env = env_class(phase)(stage=stage, drive=drive)
    obs, _ = env.reset(seed=123)
    w, h = (640, 480) if mode == "overview" else (624, 480)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(max_steps):
        obs, r, te, tr, info = env.step(act_fn(obs))
        frame = env.get_overview_frame(w, h) if mode == "overview" else env.get_pov_camera_frame(w, h)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if te or tr:
            break
    writer.release()
    env.close()
    return path


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------
def train(args):
    set_seed(args.seed)
    phase = args.phase
    cfg = dict(PHASE_DEFAULTS[phase])
    if args.lr:
        cfg["lr"] = args.lr
    timesteps = args.timesteps or cfg["timesteps"]
    Env = env_class(phase)
    curriculum, max_stage, challenge = Env.CURRICULUM, Env.MAX_STAGE, Env.CHALLENGE_STAGE
    n_envs = args.envs or ENVS
    ready_interval = N_STEPS * n_envs * 2

    stamp = time.strftime("%Y%m%d-%H%M%S")
    # no dots in names: SB3 only appends ".zip" when the name has no suffix
    trial = f"clanker_v9_p{phase}_{args.drive}_lr{cfg['lr']:.0e}_seed{args.seed}_{stamp}"
    log_dir = os.path.join(LOG_ROOT, trial)
    os.makedirs(log_dir, exist_ok=True)

    print(f"\n Clanker v9 -- Phase {phase} ({Env.__name__}), drive={args.drive}")
    print(f"-> lr {cfg['lr']}, clip {cfg['clip']}, epochs {cfg['n_epochs']}, ent {ENT_COEF}, "
          f"target_kl {TARGET_KL}, std clamp [{STD_MIN}, {STD_MAX}]")
    print(f"-> {n_envs} envs, {ready_interval:,} steps per round, {timesteps // ready_interval} rounds")
    print(f"-> gate: >={STAGE_ADVANCE_THRESHOLD:.0%} pass over last {STAGE_ADVANCE_WINDOW} episodes, "
          f"{STREAK_REQUIRED} rounds in a row; stages 1..{max_stage}, challenge {challenge}")
    for s, c in curriculum.items():
        print(f"     stage {s:2d}: " + "  ".join(f"{k}={v}" for k, v in c.items()))
    print(f"-> logging to {log_dir}\n")

    venv = SubprocVecEnv([functools.partial(make_env, phase, args.drive) for _ in range(n_envs)])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=OBS_CLIP)
    L = Learner(venv, log_dir, phase, cfg, curriculum, max_stage, challenge)
    L.apply_hyperparams()

    warmup = 0
    if args.resume_from:
        L.model.set_parameters(PPO.load(args.resume_from, device="cpu").get_parameters())
        vn = args.resume_vecnorm or (args.resume_from.replace(".zip", "") + "_vecnorm.npz")
        load_vecnorm(vn, venv)
        meta_path = args.resume_from.replace(".zip", "") + "_meta.json"
        if os.path.exists(meta_path):
            meta = json.load(open(meta_path))
            L.stage = meta["stage"]
            L.mastered_max_stage = meta.get("mastered_max_stage", False)
        if args.resume_stage:
            L.stage = args.resume_stage
        print(f"-> resumed {args.resume_from} at stage {L.stage}")
    else:
        src = args.source or (find_previous_phase_model(phase) if phase > 1 else None)
        if phase > 1 and src is None and not args.scratch:
            raise SystemExit(f"No Phase {phase - 1} model found in {LOG_ROOT}. Train Phase {phase - 1} "
                             f"first, or pass --source <path> (or --scratch to start from random weights).")
        if src and not args.scratch:
            L.model.set_parameters(PPO.load(src, device="cpu").get_parameters())
            with torch.no_grad():
                L.model.policy.log_std.fill_(float(np.log(TRANSFER_STD)))
            vn = src.replace(".zip", "") + "_vecnorm.npz"
            if os.path.exists(vn):
                c = load_vecnorm(vn, venv, prior_count=VECNORM_PRIOR_COUNT)
                print(f"-> obs normalization carried over from {vn} (weight {c:,.0f})")
            warmup = VALUE_WARMUP_ROUNDS
            print(f"-> seeded weights from {src}; std reset to {TRANSFER_STD}; "
                  f"critic warm-up {warmup} round(s)")
        else:
            print("-> starting from random weights")
        if args.resume_stage:
            L.stage = args.resume_stage

    metrics_csv = os.path.join(log_dir, "metrics.csv")
    cols = ["round", "steps", "stage", "budget", "stage_streak", "mastered_max_stage", "graduated",
            "warmup", "window_n", "pass_rate", "solve_rate", "mean_collisions", "over_budget_rate",
            "timeout_rate", "stuck_rate", "gap_rate", "route_progress", "mean_len", "fitness",
            "std_omega", "std_vx", "std_vy", "sat_omega", "sat_vx", "sat_vy",
            "use_omega", "use_vx", "use_vy", "vecnorm_count"]
    with open(metrics_csv, "w", newline="") as f:
        csv.writer(f).writerow(cols)

    n_rounds = timesteps // ready_interval
    t0 = time.time()
    saved = []
    for rnd in range(1, n_rounds + 1):
        warm = rnd <= warmup
        set_actor_trainable(L.model, not warm)
        print(f"\n===== round {rnd}/{n_rounds} -- phase {phase} stage {L.stage} "
              f"(budget {L.budget()}){' -- CRITIC WARM-UP' if warm else ''} =====")
        L.train_until(rnd * ready_interval)
        L.rounds_at_stage += 1
        event = L.check_stage_advance()
        st = L.last_window
        std, sat, use = action_diagnostics(L.model)
        tag = {"advanced": f"  <-- ADVANCED to stage {L.stage}",
               "mastered": f"  <-- MASTERED stage {max_stage}, saving, on to challenge",
               "progress": f"  <-- streak {L.stage_streak}/{STREAK_REQUIRED}",
               "graduated": "  <-- GRADUATED, saving"}.get(event, "")
        if st.get("n"):
            print(f"  window({st['n']}): pass {st['pass_rate']:.0%}  solve {st['solve_rate']:.0%}  "
                  f"coll {st['mean_collisions']:.2f}  timeout {st['timeout_rate']:.0%}  "
                  f"stuck {st['stuck_rate']:.0%}" + (f"  gap {st['gap_rate']:.0%}" if phase == 3 else "")
                  + f"  route {st['route_progress']:.0%}  len {st['mean_len']:.0f}{tag}")
        print(f"  actions: std {std[0]:.2f}/{std[1]:.2f}/{std[2]:.2f}  saturated "
              f"{sat[0]:.0%}/{sat[1]:.0%}/{sat[2]:.0%}  use |w| {use[0]:.2f} |vx| {use[1]:.2f} "
              f"|vy| {use[2]:.2f}   (omega/vx/vy)")
        print(f"  main failure: {L.main_failure(sat)}")
        if L.rounds_at_stage % STALL_HINT_ROUNDS == 0 and event is None:
            print(f"  [stall] {L.rounds_at_stage} rounds at stage {L.stage} -- see README_v9.md")

        if TENSORBOARD_AVAILABLE:
            lg = L.model.logger
            lg.record("curriculum/stage", L.stage)
            for k in ("pass_rate", "solve_rate", "mean_collisions", "timeout_rate", "stuck_rate",
                      "route_progress", "mean_len"):
                if st.get("n"):
                    lg.record(f"curriculum/{k}", st[k])
            for i, n in enumerate(("omega", "vx", "vy")):
                lg.record(f"actions/std_{n}", float(std[i]))
                lg.record(f"actions/saturated_{n}", float(sat[i]))
                lg.record(f"actions/use_{n}", float(use[i]))
            lg.dump(L.model.num_timesteps)

        if event in ("mastered", "graduated"):
            label = f"STAGE{max_stage}_SOLVED" if event == "mastered" else "CHALLENGE_GRADUATED"
            path = os.path.join(LOG_ROOT, f"{trial}_{label}_round{rnd}")
            L.model.save(path + ".zip")
            save_vecnorm(path + "_vecnorm.npz", venv)
            saved.append(path + ".zip")
            print(f"      -> saved {path}.zip")

        fit = float(np.mean(L.rec.rewards[-10:])) if L.rec.rewards else float("nan")
        with open(metrics_csv, "a", newline="") as f:
            csv.writer(f).writerow(
                [rnd, L.model.num_timesteps, L.stage, L.budget(), L.stage_streak, L.mastered_max_stage,
                 L.graduated, warm, st.get("n", 0)]
                + [f"{st[k]:.4f}" if st.get("n") else "" for k in
                   ("pass_rate", "solve_rate", "mean_collisions", "over_budget_rate", "timeout_rate",
                    "stuck_rate", "gap_rate", "route_progress", "mean_len")]
                + [f"{fit:.3f}"] + [f"{v:.4f}" for v in (*std, *sat, *use)]
                + [f"{float(venv.obs_rms.count):.0f}"])

        ck = os.path.join(log_dir, f"checkpoint_round{rnd}")
        L.model.save(ck + ".zip")
        save_vecnorm(ck + "_vecnorm.npz", venv)
        write_meta(ck + "_meta.json", L, rnd, venv)
        prune_checkpoints(log_dir, rnd)
        if L.graduated:
            print(f"\n  *** graduated at round {rnd} -- ending run ***")
            break

    set_actor_trainable(L.model, True)
    duration = time.time() - t0
    final = os.path.join(LOG_ROOT, f"{trial}_final")
    L.model.save(final + ".zip")
    save_vecnorm(final + "_vecnorm.npz", venv)
    venv.close()
    print(f"\n Final model: {final}.zip (stage {L.stage}, graduated={L.graduated})")
    for s in saved:
        print(f"   saved milestone: {s}")
    print(f" learning curve: {make_plot(trial, L, duration, os.path.join(LOG_ROOT, trial + '_learning_curve.png'))}")

    if not args.no_videos:
        os.makedirs(VIDEO_DIR, exist_ok=True)
        act = make_act_fn(L.model, final + "_vecnorm.npz")
        for mode in ("overview", "pov"):
            p_ = record_video(act, phase, max_stage, args.drive,
                              os.path.join(VIDEO_DIR, f"{trial}_{mode}.mp4"), mode)
            if p_:
                print(f" video: {p_}")


def make_act_fn(model, vecnorm_path):
    d = np.load(vecnorm_path)
    mean, var = d["mean"], d["var"]

    def act(obs):
        o = np.clip((obs - mean) / np.sqrt(var + 1e-8), -OBS_CLIP, OBS_CLIP).astype(np.float32)
        a, _ = model.predict(o, deterministic=True)
        return np.clip(a, -1.0, 1.0)
    return act


def demo(args):
    path = args.model.replace(".zip", "")
    model = PPO.load(path, device="cpu")
    act = make_act_fn(model, path + "_vecnorm.npz")
    Env = env_class(args.phase)
    env = Env(render_mode="human", stage=args.stage or Env.MAX_STAGE, drive=args.drive)
    try:
        for ep in range(args.episodes):
            obs, _ = env.reset()
            done, total = False, 0.0
            while not done:
                obs, r, te, tr, info = env.step(act(obs))
                total += r
                done = te or tr
                time.sleep(0.0 if args.fast else 1.0 / 40)
            print(f"episode {ep + 1}: reward {total:.1f}  solved={info['stage_solved']}  "
                  f"collisions={info['collisions']}" + (f"  gap_used={info.get('gap_used')}"
                                                         if args.phase == 3 else ""))
    finally:
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--model", default=None, help="--demo: model path")
    ap.add_argument("--stage", type=int, default=None, help="--demo: stage (default MAX_STAGE)")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--fast", action="store_true", help="--demo: no real-time pacing")
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--envs", type=int, default=None)
    ap.add_argument("--drive", choices=("twist", "rollers"), default="twist")
    ap.add_argument("--source", default=None, help="Phase 2/3: model to start from")
    ap.add_argument("--scratch", action="store_true", help="Phase 2/3: ignore any source model")
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--resume-vecnorm", default=None)
    ap.add_argument("--resume-stage", type=int, default=None)
    ap.add_argument("--no-videos", action="store_true")
    a = ap.parse_args()
    if a.train:
        train(a)
    elif a.demo:
        if not a.model:
            raise SystemExit("--demo needs --model")
        demo(a)
    else:
        ap.print_help()
