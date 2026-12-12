#!/usr/bin/env python3
"""Train deploy walking V6: symmetric Z2 half-period trot + laser-straight tracking.

Systematically resolves Walk V5's diagonal-stilt bifurcation (where FL/RR knees
locked extended at ~0.66 rad while FR/RL knees locked crouched at ~1.58 rad,
causing +37 deg/8s yaw drift) while preserving Walk V5's unobstructed cold-start
gait emergence:
1. Removing --axle-mean-balance's (FL+RR)-(FR+RL) diagonal-split nullspace and
   replacing it with a Walk-V5-matched total posture budget (~1.80) split cleanly
   across 0.50 s stride-averaged 3-joint (abd, hip, knee) homologous left-right
   mean (--lr-ema-pose-weight 0.50) & swing-amplitude (--lr-ema-amp-weight 0.25)
   equality, 4-leg geometric leg-length equality (--four-leg-length-weight 0.35),
   and fore-aft EMA balance (0.35 + 0.35);
2. Bidirectional normalized-space left/right actor equivariance (--bidirectional-mirror
   --mirror-weight 0.35, 14x stronger on hip/knee and 120x stronger on abduction
   than Walk V5's scale-attenuated 0.10, without front/back +/-vx conflict);
3. Keeping gentle instantaneous yaw/lateral weights (allowing natural 1.6 Hz trot
   alternating body torque) while strengthening integrated net heading/cross-track
   drift penalties (--heading-drift-weight 0.55, --lateral-drift-weight 0.40) and
   widening locomotion capture (--track-sigma 0.08, --alive-bonus 3.50,
   --speed-error-weight 0.90, --stuck-stance-weight 0.55);
4. Symmetry- and straightness-gated multi-speed V6 checkpoint selection
   (--v6-selection-metrics).
"""

from __future__ import annotations

import sys

from dillo_mjx import walking_deploy_v2 as v2


V6_DEFAULT_ARGUMENTS = (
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
    # Stride-averaged (0.50 s EMA) 4-leg & homologous L/R 3-joint symmetry (NO --axle-mean-balance!)
    "--fore-aft-ema-tau-s",
    "0.50",
    "--fore-aft-pose-weight",
    "0.35",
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
    "0.25",
    "--lr-ema-amp-scale-rad",
    "0.10",
    "--four-leg-length-weight",
    "0.35",
    "--four-leg-length-scale-m",
    "0.016",
    "--diag-foot-weight",
    "0.0",
    # Natural diagonal trot cadence & anti-chatter (proven Walk V5 regime + stronger anti-freeze)
    "--trot-phase-weight",
    "0.65",
    "--cycle-balance-weight",
    "0.20",
    "--min-cycle-s",
    "0.34",
    "--min-swing-s",
    "0.12",
    "--air-time-target-s",
    "0.18",
    "--air-time-weight",
    "0.70",
    "--nonnegative-air-reward",
    "--stuck-stance-weight",
    "0.55",
    "--stuck-stance-max-s",
    "0.30",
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
    # Strong velocity capture (sigma=0.08) + gentle instantaneous trot sway + firm net heading/drift control
    "--track-lin-weight",
    "2.50",
    "--track-ang-weight",
    "1.55",
    "--track-sigma",
    "0.08",
    "--omni-lin-progress-weight",
    "1.05",
    "--omni-ang-progress-weight",
    "0.60",
    "--pose-walk-weight",
    "0.10",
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
    "18.0",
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
    # Bidirectional L/R actor equivariance in normalized space (full strength on abduction, hip, knee)
    "--bidirectional-mirror",
    "--mirror-weight",
    "0.35",
    "--fb-mirror-weight",
    "0.0",
    "--normalized-stability-rewards",
    "--reward-clip-min",
    "-110",
    "--reward-clip-max",
    "18",
    # Deterministic nominal multi-speed & symmetry-gated checkpoint selection
    "--selection-speeds",
    "0.15",
    "0.35",
    "0.55",
    "--selection-duration-s",
    "10",
    "--selection-warmup-s",
    "2",
    "--v6-selection-metrics",
)


def _has_option(arguments, option):
    return any(
        argument == option or argument.startswith(f"{option}=")
        for argument in arguments
    )


def parse_args(argv=None):
    user_arguments = list(sys.argv[1:] if argv is None else argv)
    defaults = list(V6_DEFAULT_ARGUMENTS)
    if not _has_option(user_arguments, "--train-speeds"):
        defaults.extend(["--train-speed-range", "0.10", "0.65"])
    args = v2.parse_args([*defaults, *user_arguments])
    if not _has_option(user_arguments, "--out"):
        args.out = (
            v2.PROJECT_ROOT
            / "results"
            / f"deploy_walk_v6_{args.command_stage}_{args.preset}_seed"
            f"{args.seed}"
        )
    return args


def main(argv=None):
    v2._run(parse_args(argv))


if __name__ == "__main__":
    main()
