#!/usr/bin/env python3
"""Train deploy walking V8: whole-body CoM & 6-DOF torso glide stabilization.

Builds systematically on Walk V7 (3-D SE(2) IK reference trot in full MJX
dynamics, 720->12 blind RTNeural deploy contract with ZERO post-hoc filters)
to eliminate torso bounce, roll/pitch wobble, and 3.2 Hz cadence-rushing recoil:
1. Phase-Locked Loop (PLL) cadence locking (--ik-gait-style style_ab_glide,
   --ik-pll-lock) + matched contact timing (--stuck-stance-max-s 0.42,
   --air-time-target-s 0.25, --short-air-min-s 0.17, --clearance-target 0.023),
   locking cadence to 1.50-1.75 Hz and cutting heavy-leg (53% mass) f^2
   inertial recoil by >3x;
2. Direct whole-body Center-of-Mass (xipos/body_mass) 3-D linear acceleration
   damping (--com-accel-weight 0.40 --com-accel-scale-m-s2 4.0) and torso
   roll/pitch angular velocity & angular acceleration damping (--lin-z-weight
   6.5 --ang-xy-weight 0.50 --orient-weight 8.5 --torso-ang-accel-weight 0.30);
3. Soft-landing vertical touchdown impact damping (--touchdown-impact-weight
   0.55) + velocity-gated additive rational-quadratic CoM level-glide bonus
   (--com-glide-weight 1.10) + V8 CoM/torso calmness checkpoint selection
   (--v8-selection-metrics).
"""

from __future__ import annotations

import sys

from dillo_mjx import walking_deploy_v2 as v2


V8_DEFAULT_ARGUMENTS = (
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
    # 3-D SE(2) omnidirectional IK low-bounce glide reference (1.50-1.75 Hz, 23 mm lift) + PLL cadence lock
    "--ik-gait-style",
    "style_ab_glide",
    "--ik-pll-lock",
    "--ik-joint-weight",
    "1.55",
    "--ik-joint-sigma-rad",
    "0.22",
    "--ik-foot-weight",
    "1.30",
    "--ik-foot-sigma-m",
    "0.025",
    "--ik-contact-weight",
    "0.45",
    # Whole-body CoM (xipos) & 6-DOF torso glide stabilization
    "--lin-z-weight",
    "6.5",
    "--ang-xy-weight",
    "0.50",
    "--orient-weight",
    "8.5",
    "--com-accel-weight",
    "0.40",
    "--com-accel-scale-m-s2",
    "4.0",
    "--torso-ang-accel-weight",
    "0.30",
    "--torso-ang-accel-scale-rad-s2",
    "38.0",
    "--touchdown-impact-weight",
    "0.55",
    "--com-glide-weight",
    "1.10",
    # Planted-foot anti-skating + 23 mm low-recoil foot clearance
    "--slip-weight",
    "2.20",
    "--scuff-weight",
    "0.60",
    "--clearance-target",
    "0.023",
    # Stride-averaged (0.50 s EMA) 4-leg & homologous L/R 3-joint symmetry
    "--fore-aft-ema-tau-s",
    "0.50",
    "--fore-aft-pose-weight",
    "0.32",
    "--fore-aft-pose-scale-rad",
    "0.12",
    "--fore-aft-leg-length-weight",
    "0.38",
    "--fore-aft-leg-length-scale-m",
    "0.016",
    "--lr-ema-pose-weight",
    "0.55",
    "--lr-ema-pose-scale-rad",
    "0.10",
    "--lr-ema-amp-weight",
    "0.32",
    "--lr-ema-amp-scale-rad",
    "0.10",
    "--four-leg-length-weight",
    "0.38",
    "--four-leg-length-scale-m",
    "0.016",
    "--diag-foot-weight",
    "0.0",
    # Contact timing harmonized with 1.50-1.75 Hz (0.54 duty -> 0.31-0.36 s stance, 0.25 s swing)
    "--trot-phase-weight",
    "0.55",
    "--cycle-balance-weight",
    "0.20",
    "--min-cycle-s",
    "0.44",
    "--min-swing-s",
    "0.17",
    "--air-time-target-s",
    "0.25",
    "--air-time-weight",
    "0.65",
    "--nonnegative-air-reward",
    "--stuck-stance-weight",
    "0.55",
    "--stuck-stance-max-s",
    "0.42",
    "--stuck-stance-reset-clearance",
    "0.008",
    "--short-air-penalty-weight",
    "0.55",
    "--short-air-min-s",
    "0.17",
    "--command-aligned-lift",
    # Stronger high-frequency motor torque/action smoothness
    "--action-accel-weight",
    "6.0",
    "--joint-accel-weight",
    "54.0",
    "--quadratic-action-rate-weight",
    "0.42",
    "--action-rate-weight",
    "0.06",
    "--action-rate-scale-rad",
    "0.05",
    "--joint-velocity-weight",
    "0.0022",
    # Velocity tracking & tighter high-speed straightness
    "--track-lin-weight",
    "2.55",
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
    "0.0038",
    "--straight-yaw-weight",
    "0.35",
    "--straight-yaw-scale-rad-s",
    "0.12",
    "--straight-lateral-weight",
    "0.20",
    "--straight-lateral-scale-m-s",
    "0.08",
    "--heading-drift-weight",
    "0.72",
    "--heading-drift-scale-rad",
    "0.20",
    "--lateral-drift-weight",
    "0.52",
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
    "0.28",
    "--stand-action-rate-scale-rad",
    "0.02",
    "--stand-joint-velocity-weight",
    "0.22",
    "--stand-joint-velocity-scale-rad-s",
    "0.15",
    "--stand-body-angular-weight",
    "0.24",
    "--stand-body-angular-scale-rad-s",
    "0.08",
    "--stand-body-linear-weight",
    "0.24",
    "--stand-body-linear-scale-m-s",
    "0.03",
    "--stand-action-weight",
    "0.10",
    "--stand-action-scale-rad",
    "0.12",
    "--stand-height-weight",
    "0.22",
    "--stand-height-scale-m",
    "0.01",
    # Stronger bidirectional all-command (straight + turning) L/R actor equivariance
    "--bidirectional-mirror",
    "--mirror-weight",
    "0.92",
    "--fb-mirror-weight",
    "0.0",
    "--normalized-stability-rewards",
    "--reward-clip-min",
    "-110",
    "--reward-clip-max",
    "24",
    # Multi-speed + CoM/torso calmness + IK-orbit-fidelity checkpoint selection
    "--selection-speeds",
    "0.15",
    "0.35",
    "0.55",
    "--selection-duration-s",
    "10",
    "--selection-warmup-s",
    "2",
    "--v8-selection-metrics",
)


def _has_option(arguments, option):
    return any(
        argument == option or argument.startswith(f"{option}=")
        for argument in arguments
    )


def parse_args(argv=None):
    user_arguments = list(sys.argv[1:] if argv is None else argv)
    defaults = list(V8_DEFAULT_ARGUMENTS)
    if not _has_option(user_arguments, "--train-speeds"):
        defaults.extend(["--train-speed-range", "0.10", "0.65"])
    args = v2.parse_args([*defaults, *user_arguments])
    if not _has_option(user_arguments, "--out"):
        args.out = (
            v2.PROJECT_ROOT
            / "results"
            / f"deploy_walk_v8_{args.command_stage}_{args.preset}_seed"
            f"{args.seed}"
        )
    return args


def main(argv=None):
    v2._run(parse_args(argv))


if __name__ == "__main__":
    main()
