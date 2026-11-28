"""
eval_v9.py -- evaluate a trained v9 model stage by stage.

    python eval_v9.py --phase 3 --model v9_logs/<run>_STAGE16_SOLVED_round412 --stages 7 13 16
    python eval_v9.py --phase 3 --model <same> --stages 16 --drive rollers   # sim-to-sim check

--drive rollers runs the policy on the physical-roller robot it was NOT
trained on (if you trained with the default twist drive). If it still
passes there, the policy is not relying on quirks of the simplified drive
model -- a cheap stand-in for a sim-to-real test.

Per stage: pass (solved AND collisions <= budget), solve, mean collisions,
timeout / stuck, gap use (Phase 3), mean episode length, and how the
policy uses its three actions (mean |omega|, |vx|, |vy| and the share of
mean actions beyond +-0.95 -- high saturation means bang-bang control).
"""

import argparse
import multiprocessing as mp
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import numpy as np


def env_class(phase):
    if phase == 1:
        from house_env_v9_p1 import HouseEnvP1
        return HouseEnvP1
    if phase == 2:
        from house_env_v9_p2 import HouseEnvP2
        return HouseEnvP2
    from house_env_v9_p3 import HouseEnvP3
    return HouseEnvP3


def run(args):
    phase, model_path, stage, seed, drive, stochastic = args
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    model = PPO.load(model_path, device="cpu")
    d = np.load(model_path + "_vecnorm.npz")
    mean, var = d["mean"], d["var"]
    env = env_class(phase)(stage=stage, drive=drive)
    obs, _ = env.reset(seed=seed)
    budget = env.stage_cfg["budget"]
    acts, sats = [], []
    done = False
    while not done:
        o = np.clip((obs - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)
        with torch.no_grad():
            mu = model.policy.get_distribution(torch.as_tensor(o)[None]).distribution.mean[0].numpy()
        a, _ = model.predict(o, deterministic=not stochastic)
        a = np.clip(a, -1, 1)
        acts.append(np.abs(a))
        sats.append(np.abs(mu) > 0.95)
        obs, r, te, tr, info = env.step(a)
        done = te or tr
    env.close()
    return stage, dict(solved=info["stage_solved"], coll=info["collisions"],
                       passed=info["stage_solved"] and info["collisions"] <= budget,
                       timeout=info["timeout"], stuck=info["stuck"], gap=info.get("gap_used", False),
                       length=len(acts), use=np.mean(acts, axis=0), sat=np.mean(sats, axis=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stages", type=int, nargs="+", default=None)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    ap.add_argument("--drive", choices=("twist", "rollers"), default="twist")
    ap.add_argument("--stochastic", action="store_true")
    a = ap.parse_args()
    path = a.model[:-4] if a.model.endswith(".zip") else a.model
    Env = env_class(a.phase)
    stages = a.stages or [Env.MAX_STAGE]
    jobs = [(a.phase, path, s, 5000 + e, a.drive, a.stochastic) for s in stages for e in range(a.episodes)]
    res = {}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for s, r in pool.imap_unordered(run, jobs):
            res.setdefault(s, []).append(r)
    print(f"\nmodel {path}\nphase {a.phase}, drive={a.drive}, "
          f"{'stochastic' if a.stochastic else 'deterministic'} actions")
    for s in stages:
        rs = res[s]
        f = lambda k: np.mean([r[k] for r in rs])
        use = np.mean([r["use"] for r in rs], axis=0)
        sat = np.mean([r["sat"] for r in rs], axis=0)
        print(f"stage {s:2d} (budget {Env.CURRICULUM[s]['budget']}): pass {f('passed'):4.0%}  "
              f"solve {f('solved'):4.0%}  coll {f('coll'):.2f}  timeout {f('timeout'):3.0%}  "
              f"stuck {f('stuck'):3.0%}" + (f"  gap {f('gap'):3.0%}" if a.phase == 3 else "")
              + f"  len {f('length'):.0f}  |w| {use[0]:.2f} |vx| {use[1]:.2f} |vy| {use[2]:.2f}"
              f"  saturated {sat.max():.0%}  (n={len(rs)})")


if __name__ == "__main__":
    main()
