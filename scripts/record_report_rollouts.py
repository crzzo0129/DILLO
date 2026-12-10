#!/usr/bin/env python3
"""Record closed-loop rollouts of the trained policies for offline report rendering.

Runs on a CPU instance (no OpenGL needed). Policies stay on the cluster; only
compact qpos trajectories + telemetry are written (gzip JSON) so they can be
replayed kinematically and rendered elsewhere.

    python -m scripts.record_report_rollouts --out results/report_rollouts
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from scripts.benchmark_stage4_autonomous_switching import run_stage4_trial
from scripts.benchmark_terrain_boundary import (
    DEFAULT_ROLL_XML,
    DEFAULT_WALK_XML,
    run_single_trial,
)

ROOT = Path(__file__).resolve().parents[1]
P = {
    "walk_v4": ROOT / "results/deploy_walk_v4_mixed_h100_v2/policy_best.json",
    "walk_48m": ROOT / "results/stage2_walk_rough35_fs_v1/policy_48m.json",
    "roll_v6": ROOT / "results/rolling_convex_v6_dr_ppo/student_rtneural.json",
    "r2s": ROOT / "results/roll_to_stand_convex_v1/brake_full/policy_rtneural.json",
    "s2r": ROOT / "results/stand_to_roll_convex_v3/slightly_open_rtneural.json",
    "estimator": ROOT / "results/stage3b_terrain_estimator/terrain_estimator.json",
    "bank": ROOT / "results/rolling_convex_v6_dr_ppo/handoff_bank_convex.npz",
    "cem": ROOT / "results/rollingquad_abd10_high_speed_zero_contact_refine_smoke/01_zero_contact_speed_refine/best_phase_controller.json",
}


def boundary_job(name, mode, policy, terrain, level, steps=400, cmd_schedule=None, seed=401):
    return ("boundary", name, {
        "mode": mode,
        "terrain_type": terrain,
        "level": level,
        "seed": seed,
        "smooth_passes": 1,
        "steps": steps,
        "policy_path": str(P[policy]),
        "xml_path": str(DEFAULT_WALK_XML if mode == "walk" else DEFAULT_ROLL_XML),
        "handoff_bank": str(P["bank"]),
        "cmd_schedule": cmd_schedule,
        "record_every": 2,
        "policy_key": policy,
    })


def stage4_job(track, seed, max_seconds=40.0):
    return ("stage4", f"stage4_{track}_{seed}", {
        "track_name": track,
        "strategy": "auto_switch",
        "seed": seed,
        "max_seconds": max_seconds,
        "crouch_ramp_s": 0.0,
        "crouch_settle_s": 0.15,
        "s2r_mode": "cem_crouch",
        "cem_controller": str(P["cem"]),
        "walk_policy": str(P["walk_v4"]),
        "s2r_policy": str(P["s2r"]),
        "roll_policy": str(P["roll_v6"]),
        "r2s_policy": str(P["r2s"]),
        "handoff_bank": str(P["bank"]),
        "estimator_json": str(P["estimator"]),
        "xml_path": str(DEFAULT_ROLL_XML),
        "record_every": 2,
    })


def run_job(job):
    kind, name, args = job
    row = run_single_trial(args) if kind == "boundary" else run_stage4_trial(args)
    meta = {k: v for k, v in args.items() if k not in ("cmd_schedule",)}
    return name, kind, meta, args.get("cmd_schedule"), row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results/report_rollouts")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--stage4-seeds", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=None, help="run only these job names")
    args = ap.parse_args(argv)
    for k, p in P.items():
        if not p.exists():
            raise SystemExit(f"missing {k}: {p}")

    steer = [(0.0, 0.55, 0.0, 0.0), (3.0, 0.55, 0.0, 0.07), (6.0, 0.55, 0.0, -0.07)]
    jobs = [
        boundary_job("roll_flat_steer", "roll", "roll_v6", "slope", 0.0, steps=450, cmd_schedule=steer),
        boundary_job("roll_flat_straight", "roll", "roll_v6", "slope", 0.0, steps=450),
        boundary_job("rough35_roll_v6", "roll", "roll_v6", "rough", 0.035),
        boundary_job("rough35_walk_v4", "walk", "walk_v4", "rough", 0.035),
        boundary_job("rough35_walk_48m", "walk", "walk_48m", "rough", 0.035),
        boundary_job("slope+6_walk_v4", "walk", "walk_v4", "slope", 6.0),
        boundary_job("slope+6_walk_48m", "walk", "walk_48m", "slope", 6.0),
        boundary_job("slope+6_roll_v6", "roll", "roll_v6", "slope", 6.0),
        boundary_job("slope-6_roll_v6", "roll", "roll_v6", "slope", -6.0),
    ]
    for track in ("roll_first", "walk_first"):
        for s in range(args.stage4_seeds):
            jobs.append(stage4_job(track, 400 + s))
    if args.only:
        jobs = [j for j in jobs if j[1] in set(args.only)]

    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, kind, meta, sched, row in pool.map(run_job, jobs):
            traj = row.pop("trajectory", None)
            payload = {"name": name, "kind": kind, "meta": meta, "cmd_schedule": sched, "result": row, "trajectory": traj}
            with gzip.open(args.out / f"{name}.json.gz", "wt", encoding="utf-8") as fh:
                json.dump(payload, fh, separators=(",", ":"))
            summary = {k: row.get(k) for k in (
                "survived", "fail_reason", "goal_reached", "total_distance_m", "distance_m",
                "mean_vx_m_s", "elapsed_s", "torque_sq_per_m", "num_switches", "max_abs_y_m")}
            summary["frames"] = len(traj["t"]) if traj else 0
            index.append({"name": name, **summary})
            print(json.dumps(index[-1]), flush=True)
    (args.out / ("index.json" if not args.only else "index_partial.json")).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
