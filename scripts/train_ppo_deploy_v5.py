#!/usr/bin/env python3
"""Train deploy walking V5: natural-cadence omnidirectional trot across rough & sloped terrains.

Systematically eliminates V4's 6.88 Hz micro-shuffle vibration by:
1. Replacing instantaneous per-step fore/aft leg-length locking with stride-averaged
   (0.50 s EMA) posture/leg-length balance during motion;
2. Activating explicit diagonal trot phase alternation + minimum stride period (0.34 s)
   and short-step touchdown penalties (< 0.13 s);
3. Penalizing second-order physical action jerk ||Delta^2 a * ACTION_SCALE||^2 and
   gating foot-lift reward by command-aligned foot velocity;
4. Training cold-start across omnidirectional commands, 0-38 mm 2-D rough heightfields,
   and +/-10 deg omnidirectional slopes, while preserving the 36x20 -> 12 C++ ABI;
5. Rejecting >=4.5 Hz vibration checkpoints via FFT spectral energy gating.
"""

from __future__ import annotations

import sys

from dillo_mjx import walking_deploy_v2 as v2


V5_DEFAULT_ARGUMENTS = (
    "--stage",
    "mixed",
    "--omnidirectional-commands",
    "--domain-randomization",
    "--collision-model",
    "foot-spheres",
    "--terrain-max-height",
    "0.038",
    "--terrain-slope-max-deg",
    "10.0",
    "--terrain-slope-probability",
    "0.45",
    "--observation-noise",
    "0.30",
    "--command-deadzone",
    "0.10",
    "--stand-probability",
    "0.20",
    "--axle-mean-balance",
    "--fore-aft-ema-tau-s",
    "0.50",
    "--fore-aft-pose-weight",
    "0.60",
    "--fore-aft-pose-scale-rad",
    "0.12",
    "--fore-aft-leg-length-weight",
    "0.80",
    "--fore-aft-leg-length-scale-m",
    "0.015",
    "--trot-phase-weight",
    "0.60",
    "--cycle-balance-weight",
    "0.15",
    "--min-cycle-s",
    "0.34",
    "--min-swing-s",
    "0.12",
    "--air-time-target-s",
    "0.18",
    "--air-time-weight",
    "0.65",
    "--nonnegative-air-reward",
    "--stuck-stance-weight",
    "0.32",
    "--stuck-stance-max-s",
    "0.32",
    "--stuck-stance-reset-clearance",
    "0.008",
    "--short-air-penalty-weight",
    "0.30",
    "--short-air-min-s",
    "0.12",
    "--command-aligned-lift",
    "--action-accel-weight",
    "4.0",
    "--joint-accel-weight",
    "42.0",
    "--quadratic-action-rate-weight",
    "0.25",
    "--action-rate-weight",
    "0.04",
    "--action-rate-scale-rad",
    "0.05",
    "--joint-velocity-weight",
    "0.0018",
    "--track-lin-weight",
    "2.20",
    "--track-ang-weight",
    "1.40",
    "--track-sigma",
    "0.08",
    "--omni-lin-progress-weight",
    "0.95",
    "--omni-ang-progress-weight",
    "0.55",
    "--pose-walk-weight",
    "0.10",
    "--z-min",
    "0.115",
    "--alive-bonus",
    "5.00",
    "--termination-penalty",
    "90.0",
    "--entropy-cost",
    "0.0035",
    "--straight-yaw-weight",
    "0.18",
    "--straight-yaw-scale-rad-s",
    "0.12",
    "--straight-lateral-weight",
    "0.12",
    "--straight-lateral-scale-m-s",
    "0.08",
    "--heading-drift-weight",
    "0.20",
    "--heading-drift-scale-rad",
    "0.15",
    "--lateral-drift-weight",
    "0.15",
    "--lateral-drift-scale-m",
    "0.12",
    "--speed-error-weight",
    "0.55",
    "--forward-progress-weight",
    "0.50",
    "--front-hip-response-weight",
    "15",
    "--stand-action-rate-weight",
    "0.25",
    "--stand-action-rate-scale-rad",
    "0.02",
    "--stand-joint-velocity-weight",
    "0.20",
    "--stand-joint-velocity-scale-rad-s",
    "0.15",
    "--stand-body-angular-weight",
    "0.20",
    "--stand-body-angular-scale-rad-s",
    "0.08",
    "--stand-body-linear-weight",
    "0.20",
    "--stand-body-linear-scale-m-s",
    "0.03",
    "--stand-action-weight",
    "0.08",
    "--stand-action-scale-rad",
    "0.12",
    "--stand-height-weight",
    "0.20",
    "--stand-height-scale-m",
    "0.01",
    "--mirror-weight",
    "0.10",
    "--scale-aware-mirror",
    "--normalized-stability-rewards",
    "--reward-clip-min",
    "-110",
    "--reward-clip-max",
    "18",
    "--selection-speeds",
    "0.10",
    "0.30",
    "0.60",
    "--selection-duration-s",
    "10",
    "--selection-warmup-s",
    "2",
    "--selection-deploy-perturbations",
    "--v5-selection-metrics",
)


def _has_option(arguments, option):
    return any(
        argument == option or argument.startswith(f"{option}=")
        for argument in arguments
    )


def parse_args(argv=None):
    user_arguments = list(sys.argv[1:] if argv is None else argv)
    defaults = list(V5_DEFAULT_ARGUMENTS)
    if not _has_option(user_arguments, "--train-speeds"):
        defaults.extend(["--train-speed-range", "0.10", "0.65"])
    args = v2.parse_args([*defaults, *user_arguments])
    if not _has_option(user_arguments, "--out"):
        args.out = (
            v2.PROJECT_ROOT
            / "results"
            / f"deploy_walk_v5_{args.command_stage}_{args.preset}_seed"
            f"{args.seed}"
        )
    return args


def main(argv=None):
    v2._run(parse_args(argv))


if __name__ == "__main__":
    main()
