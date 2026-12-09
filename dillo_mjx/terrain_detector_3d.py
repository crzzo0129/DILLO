"""Stage 3A: Online proprioceptive terrain detector and hysteresis mode-switch FSM."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class TerrainDetectorConfig:
    """Calibrated thresholds for 50 Hz 20x36 proprioceptive history."""

    ema_alpha: float = 0.15

    # Walk baseline (Stage 1: flat 0 mm gyro_hf=0.304, grav_jitter=0.0052).
    walk_gyro_hf_flat: float = 0.305
    walk_gyro_hf_scale: float = 0.045
    walk_grav_jitter_flat: float = 0.0053
    walk_grav_jitter_scale: float = 0.0018
    walk_rough_high: float = 1.6
    walk_flat_low: float = 0.8

    # Roll dual-signal baseline (Stage 1: flat grav_jitter=0.0047, |wy|~4.0 rad/s).
    roll_grav_jitter_flat: float = 0.0050
    roll_grav_jitter_scale: float = 0.0025
    roll_bump_high: float = 1.8
    roll_radius_m: float = 0.1275
    roll_stall_high: float = 0.45
    roll_flat_low: float = 0.7

    # Hysteresis confirmation streaks at 50 Hz.
    rough_confirm_steps: int = 8
    flat_confirm_steps: int = 35


class ProprioceptiveTerrainDetector:
    """Mode-aware online terrain roughness and stall detector from 20x36 history."""

    def __init__(self, config: TerrainDetectorConfig | None = None):
        self.config = config or TerrainDetectorConfig()
        self.reset()

    def reset(self) -> None:
        self._last_mode: str | None = None
        self._walk_ema: float | None = None
        self._bump_ema: float | None = None
        self._stall_ema: float | None = None
        self._rough_streak = 0
        self._flat_streak = 0

    def _ema(self, prev: float | None, value: float) -> float:
        if prev is None:
            return float(value)
        a = self.config.ema_alpha
        return float((1.0 - a) * prev + a * value)

    def update(
        self,
        history_20x36: np.ndarray,
        action_scale: np.ndarray,
        *,
        mode: str,
        cmd_vx: float,
    ) -> dict:
        if mode not in ("walk", "roll"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        hist = np.asarray(history_20x36, dtype=np.float32)
        if hist.shape != (20, 36):
            raise ValueError(f"Expected (20, 36) history, got {hist.shape}")
        scale = np.asarray(action_scale, dtype=np.float32)

        if self._last_mode is not None and self._last_mode != mode:
            self._rough_streak = 0
            self._flat_streak = 0
        self._last_mode = mode

        gyro = hist[:, 0:3]
        grav = hist[:, 3:6]
        gyro_diff = np.diff(gyro, axis=0)
        gyro_hf_rms = float(np.sqrt(np.mean(gyro_diff * gyro_diff)))
        mean_abs_roll_rate = float(np.mean(np.abs(gyro[:, 1])))
        joint_track_res = float(np.sqrt(np.mean((hist[0, 12:24] - hist[0, 24:36] * scale) ** 2)))

        cfg = self.config
        if mode == "walk":
            grav_jitter = float(np.mean(np.std(grav[:, 0:2], axis=0)))
            z_gyro = max(0.0, (gyro_hf_rms - cfg.walk_gyro_hf_flat) / cfg.walk_gyro_hf_scale)
            z_grav = max(0.0, (grav_jitter - cfg.walk_grav_jitter_flat) / cfg.walk_grav_jitter_scale)
            rough_raw = 0.5 * (z_gyro + z_grav)
            self._walk_ema = self._ema(self._walk_ema, rough_raw)
            bump_score = self._walk_ema
            stall_score = 0.0
            rough_hit = self._walk_ema >= cfg.walk_rough_high
            flat_hit = self._walk_ema <= cfg.walk_flat_low
            roughness_score = self._walk_ema
        else:
            grav_jitter = float(np.std(grav[:, 1]))
            bump_raw = max(0.0, (grav_jitter - cfg.roll_grav_jitter_flat) / cfg.roll_grav_jitter_scale)
            expected_wy = max(abs(float(cmd_vx)) / cfg.roll_radius_m, 2.0)
            stall_raw = (
                max(0.0, (expected_wy - mean_abs_roll_rate) / expected_wy)
                if abs(float(cmd_vx)) >= 0.25
                else 0.0
            )
            self._bump_ema = self._ema(self._bump_ema, bump_raw)
            self._stall_ema = self._ema(self._stall_ema, stall_raw)
            bump_score = self._bump_ema
            stall_score = self._stall_ema
            rough_hit = (self._bump_ema >= cfg.roll_bump_high) or (self._stall_ema >= cfg.roll_stall_high)
            flat_hit = (self._bump_ema <= cfg.roll_flat_low) and (self._stall_ema <= 0.20)
            roughness_score = max(
                self._bump_ema / cfg.roll_bump_high,
                self._stall_ema / cfg.roll_stall_high,
            )

        if rough_hit:
            self._rough_streak += 1
            self._flat_streak = 0
        elif flat_hit:
            self._flat_streak += 1
            self._rough_streak = 0
        else:
            self._rough_streak = 0
            self._flat_streak = 0

        rough_confirmed = self._rough_streak >= cfg.rough_confirm_steps
        flat_confirmed = self._flat_streak >= cfg.flat_confirm_steps

        trigger_source = "none"
        if rough_confirmed:
            if mode == "walk":
                trigger_source = "walk_rough"
            elif stall_score >= cfg.roll_stall_high and (
                stall_score / cfg.roll_stall_high >= bump_score / cfg.roll_bump_high
            ):
                trigger_source = "roll_stall"
            else:
                trigger_source = "roll_bump"

        return {
            "mode": mode,
            "gyro_hf_rms": gyro_hf_rms,
            "grav_jitter": grav_jitter,
            "mean_abs_roll_rate": mean_abs_roll_rate,
            "joint_track_res": joint_track_res,
            "roughness_score": float(roughness_score),
            "bump_score": float(bump_score),
            "stall_score": float(stall_score),
            "rough_streak": int(self._rough_streak),
            "flat_streak": int(self._flat_streak),
            "rough_confirmed": bool(rough_confirmed),
            "flat_confirmed": bool(flat_confirmed),
            "trigger_source": trigger_source,
        }


class ModeSwitchStateMachine:
    """Hysteresis + dwell-lock + safe-brake interlock state machine."""

    VALID_STATES = ("WALK", "STAND_TO_ROLL", "ROLL", "BRAKE_FOR_STAND", "ROLL_TO_STAND")

    def __init__(
        self,
        *,
        initial_state: str = "WALK",
        dwell_s: float = 2.5,
        brake_vx_m_s: float = 0.38,
        safe_stand_speed_m_s: float = 0.45,
        stall_immediate_score: float = 0.55,
        brake_timeout_s: float = 1.2,
    ):
        if initial_state not in self.VALID_STATES:
            raise ValueError(f"Invalid initial_state: {initial_state!r}")
        self.state = initial_state
        self.dwell_s = float(dwell_s)
        self.brake_vx_m_s = float(brake_vx_m_s)
        self.safe_stand_speed_m_s = float(safe_stand_speed_m_s)
        self.stall_immediate_score = float(stall_immediate_score)
        self.brake_timeout_s = float(brake_timeout_s)
        self.time_in_state_s = 0.0

    def _enter(self, new_state: str) -> str:
        old = self.state
        self.state = new_state
        self.time_in_state_s = 0.0
        return f"{old}->{new_state}"

    def complete_stand_to_roll(self) -> str:
        return self._enter("ROLL")

    def complete_roll_to_stand(self) -> str:
        return self._enter("WALK")

    def step(
        self,
        detector_out: dict,
        *,
        cmd_vx: float,
        dt_s: float = 0.02,
        est_speed_m_s: float | None = None,
    ) -> dict:
        self.time_in_state_s += float(dt_s)
        event = None
        applied_vx = float(cmd_vx)

        if self.state == "WALK":
            if (
                self.time_in_state_s >= self.dwell_s
                and detector_out.get("flat_confirmed")
                and abs(float(cmd_vx)) >= 0.35
            ):
                event = self._enter("STAND_TO_ROLL")
        elif self.state == "ROLL":
            if self.time_in_state_s >= self.dwell_s and detector_out.get("rough_confirmed"):
                event = self._enter("BRAKE_FOR_STAND")
                applied_vx = math.copysign(self.brake_vx_m_s, cmd_vx) if abs(cmd_vx) > 1e-6 else self.brake_vx_m_s
        elif self.state == "BRAKE_FOR_STAND":
            applied_vx = math.copysign(self.brake_vx_m_s, cmd_vx) if abs(cmd_vx) > 1e-6 else self.brake_vx_m_s
            speed_ok = est_speed_m_s is not None and abs(float(est_speed_m_s)) <= self.safe_stand_speed_m_s
            stalled = float(detector_out.get("stall_score", 0.0)) >= self.stall_immediate_score
            timed_out = self.time_in_state_s >= self.brake_timeout_s
            if speed_ok or stalled or timed_out:
                event = self._enter("ROLL_TO_STAND")
                applied_vx = 0.0

        return {
            "state": self.state,
            "applied_vx": float(applied_vx),
            "transition_event": event,
            "time_in_state_s": float(self.time_in_state_s),
        }
