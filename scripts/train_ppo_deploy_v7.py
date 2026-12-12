#!/usr/bin/env python3
"""Train deploy walking V7: 3-D SE(2) IK reference-guided trot in full MJX dynamics.

Combines Style 1 (1.85 Hz balanced trot) and Style 2 (1.55 Hz long-stride trot)
via the speed-adaptive ``style_ab_adaptive`` (1.55-1.80 Hz, 28 mm lift) 3-D IK
reference, trained closed-loop in MJX contact dynamics (kp=5.0, kd=0.1, +-3 N*m):
1. Causal phase-matched 1-step orbit tracking (--ik-gait-style style_ab_adaptive,
   --ik-joint-weight 1.45, --ik-foot-weight 1.25, --ik-contact-weight 0.40)
   requiring ZERO external phase clock in the 720->12 RTNeural deploy actor;
2. 4.4x stronger planted-foot anti-slip constraint (--slip-weight 2.20,
   --scuff-weight 0.60, --clearance-target 0.028) eliminating foot skating and
   rear-thigh lock across straight walking, rough terrain, +8 deg slopes, and
   mirror-symmetric +-wz turning;
3. Stronger bidirectional all-command left/right actor equivariance
   (--bidirectional-mirror --mirror-weight 0.80) and V7 active-rear-hip +
   IK-orbit-fidelity checkpoint selection (--v7-selection-metrics).
"""

from __future__ import annotations

import sys

from dillo_mjx import walking_deploy_v2 as v2


V7_DEFAULT_ARGUMENTS = (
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
    "0.42",
    "--observation-noise",
    "0.25",
    "--command-deadzone",
    "0.10",
    "--stand-probability",
    "0.18",
    # 3-D SE(2) omnidirectional IK gait reference (Style 1 + Style 2 adaptive 1.55-1.80 Hz)
    "--ik-gait-style",
    "style_ab_adaptive",
    "--ik-joint-weight",
    "1.45",
    "--ik-joint-sigma-rad",
    "0.22",
    "--ik-foot-weight",
    "1.25",
    "--ik-foot-sigma-m",
    "0.026",
    "--ik-contact-weight",
    "0.40",
    # Anti-skating planted stance + 28 mm matched foot clearance
    "--slip-weight",
    "2.20",
    "--scuff-weight",
    "0.60",
    "--clearance-target",
    "0.028",
    # Stride-averaged (0.50 s EMA) 4-leg & homologous L/R 3-joint symmetry
    "--fore-aft-ema-tau-s",
    "0.50",
    "--fore-aft-pose-weight",
    "0.30",
    "--fore-aft-pose-scale-rad",
    "0.12",
    "--fore-aft-leg-length-weight",
    "0.35",
    "--fore-aft-leg-length-scale-m",
    "0.016",
    "--lr-ema-pose-weight",
    "0.50",
    "--lr-ema-pose-scale-rad",
    "0.10",
    "--lr-ema-amp-weight",
    "0.30",
    "--lr-ema-amp-scale-rad",
    "0.10",
    "--four-leg-length-weight",
    "0.35",
    "--four-leg-length-scale-m",
    "0.016",
    "--diag-foot-weight",
    "0.0",
    # Natural diagonal trot cadence & anti-chatter
    "--trot-phase-weight",
    "0.55",
    "--cycle-balance-weight",
    "0.20",
    "--min-cycle-s",
    "0.36",
    "--min-swing-s",
    "0.13",
    "--air-time-target-s",
    "0.22",
    "--air-time-weight",
    "0.65",
    "--nonnegative-air-reward",
    "--stuck-stance-weight",
    "0.55",
    "--stuck-stance-max-s",
    "0.32",
    "--stuck-stance-reset-clearance",
    "0.008",
    "--short-air-penalty-weight",
    "0.35",
    "--short-air-min-s",
    "0.13",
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
    "0.0016",
    # Velocity tracking & straightness (proven Walk V6 v2 balance)
    "--track-lin-weight",
    "2.50",
    "--track-ang-weight",
    "1.65",
    "--track-sigma",
    "0.08",
    "--omni-lin-progress-weight",
    "1.05",
    "--omni-ang-progress-weight",
    "0.65",
    "--pose-walk-weight",
    "0.02",
    "--z-min",
    "0.115",
    "--alive-bonus",
    "3.50",
    "--termination-penalty",
    "90.0",
    "--entropy-cost",
    "0.0040",
    "--straight-yaw-weight",
    "0.25",
    "--straight-yaw-scale-rad-s",
    "0.12",
    "--straight-lateral-weight",
    "0.16",
    "--straight-lateral-scale-m-s",
    "0.08",
    "--heading-drift-weight",
    "0.55",
    "--heading-drift-scale-rad",
    "0.20",
    "--lateral-drift-weight",
    "0.40",
    "--lateral-drift-scale-m",
    "0.15",
    "--speed-error-weight",
    "0.90",
    "--forward-progress-weight",
    "0.75",
    "--front-hip-response-weight",
    "0.0",
    # Quiet symmetric stand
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
    "0.10",
    "--stand-action-scale-rad",
    "0.12",
    "--stand-height-weight",
    "0.20",
    "--stand-height-scale-m",
    "0.01",
    # Stronger bidirectional all-command (straight + turning) L/R actor equivariance
    "--bidirectional-mirror",
    "--mirror-weight",
    "0.80",
    "--fb-mirror-weight",
    "0.0",
    "--normalized-stability-rewards",
    "--reward-clip-min",
    "-110",
    "--reward-clip-max",
    "22",
    # Multi-speed + active-rear-hip + IK-orbit-fidelity checkpoint selection
    "--selection-speeds",
    "0.15",
    "0.35",
    "0.55",
    "--selection-duration-s",
    "10",
    "--selection-warmup-s",
    "2",
    "--v7-selection-metrics",
)


def _has_option(arguments, option):
    return any(
        argument == option or argument.startswith(f"{option}=")
        for argument in arguments
    )


def parse_args(argv=None):
    user_arguments = list(sys.argv[1:] if argv is None else argv)
    defaults = list(V7_DEFAULT_ARGUMENTS)
    if not _has_option(user_arguments, "--train-speeds"):
        defaults.extend(["--train-speed-range", "0.10", "0.65"])
    args = v2.parse_args([*defaults, *user_arguments])
    if not _has_option(user_arguments, "--out"):
        args.out = (
            v2.PROJECT_ROOT
            / "results"
            / f"deploy_walk_v7_{args.command_stage}_{args.preset}_seed"
            f"{args.seed}"
        )
    return args


def main(argv=None):
    v2._run(parse_args(argv))


if __name__ == "__main__":
    main()
