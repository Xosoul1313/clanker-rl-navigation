# Version history

Only v9 is included in this repository. Earlier versions are summarized here for context.

| Version | What changed | Outcome |
|---|---|---|
| v1–v3 | From-scratch PyTorch PPO with population-based training (PBT); differential (tank) drive; an oval race track, then a four-room house | Persistent oscillation; led to a room-by-room curriculum, an anti-loiter penalty and collision resets |
| SB3 port | Switched to Stable-Baselines3 PPO with parallel PyBullet environments and observation normalization | The training framework used from here on |
| v1d–v1g (mecanum) | Mecanum drive with a 3-D action (turn, forward, strafe) and the 16-number observation; "ratchet" curriculum | Mecanum control in place; the simulated wheels could not truly strafe (found later, in v9) |
| v6–v7h | Furniture phase (Phase 2) with thin chair and table legs; transfer fine-tuning and PBT variants | Phase 2 model solved stage 8 (round 485), the starting point for Phase 3 |
| v8–v8f | Replica of a real two-room house with a 1.5 ft gap (Phase 3); explicit gap waypoint | Stalled at the first 1.5 ft gap stage, see [diagnosis.md](diagnosis.md) |
| **v9** | Restart from Phase 1: bounded policy, mecanum drive model, measured geometry, shortest-path reward, door and gap precision steps | Phases 1–2 graduated; Phase 3 passed 16 of 17 stages |
