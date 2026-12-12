"""Stage 3A: Online proprioceptive terrain detector and hysteresis mode-switch FSM."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class TerrainDetectorConfig:
    """Calibrated thresholds for 50 Hz 20x36 proprioceptive history."""

    ema_alpha: float = 0.12

    # Walk baseline (Stage 1: flat 0 mm gyro_hf=0.304, grav_jitter=0.0052).
    walk_gyro_hf_flat: float = 0.305
    walk_gyro_hf_scale: float = 0.045
    walk_grav_jitter_flat: float = 0.0053
    walk_grav_jitter_scale: float = 0.0018
    walk_rough_high: float = 1.6
    walk_flat_low: float = 0.72

    # Roll dual-signal baseline (flat periodic peak gj_max=0.0193, max stall=0.16).
    roll_grav_jitter_flat: float = 0.014
    roll_grav_jitter_scale: float = 0.004
    roll_bump_high: float = 2.6
    roll_radius_m: float = 0.1275
    roll_stall_high: float = 0.30
    roll_flat_low: float = 1.0

    # Hysteresis confirmation streaks at 50 Hz.
    rough_confirm_steps: int = 8
    flat_confirm_steps: int = 30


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
    """Hysteresis + dwell-lock + symmetric-settle + safe-brake interlock state machine."""

    VALID_STATES = (
        "WALK",
        "SETTLE_FOR_ROLL",
        "STAND_TO_ROLL",
        "ROLL",
        "BRAKE_FOR_STAND",
        "ROLL_TO_STAND",
    )

    def __init__(
        self,
        *,
        initial_state: str = "WALK",
        dwell_s: float = 2.5,
        brake_vx_m_s: float = 0.38,
        safe_stand_speed_m_s: float = 0.45,
        stall_immediate_score: float = 0.55,
        brake_timeout_s: float = 1.2,
        settle_before_roll: bool = False,
        settle_min_s: float = 0.26,
        settle_timeout_s: float = 0.70,
        settle_max_vx_m_s: float = 0.10,
        settle_max_wz_rad_s: float = 0.12,
        settle_max_lr_asym_rad: float = 0.14,
    ):
        if initial_state not in self.VALID_STATES:
            raise ValueError(f"Invalid initial_state: {initial_state!r}")
        self.state = initial_state
        self.dwell_s = float(dwell_s)
        self.brake_vx_m_s = float(brake_vx_m_s)
        self.safe_stand_speed_m_s = float(safe_stand_speed_m_s)
        self.stall_immediate_score = float(stall_immediate_score)
        self.brake_timeout_s = float(brake_timeout_s)
        self.settle_before_roll = bool(settle_before_roll)
        self.settle_min_s = float(settle_min_s)
        self.settle_timeout_s = float(settle_timeout_s)
        self.settle_max_vx_m_s = float(settle_max_vx_m_s)
        self.settle_max_wz_rad_s = float(settle_max_wz_rad_s)
        self.settle_max_lr_asym_rad = float(settle_max_lr_asym_rad)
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
        est_wz_rad_s: float | None = None,
        lr_joint_asym_rad: float | None = None,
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
                if self.settle_before_roll:
                    event = self._enter("SETTLE_FOR_ROLL")
                    applied_vx = 0.0
                else:
                    event = self._enter("STAND_TO_ROLL")
        elif self.state == "SETTLE_FOR_ROLL":
            applied_vx = 0.0
            # Abort settle back to WALK if rough/uphill terrain appears while settling
            if detector_out.get("rough_confirmed"):
                event = self._enter("WALK")
                applied_vx = float(cmd_vx)
            else:
                speed_quiet = est_speed_m_s is None or abs(float(est_speed_m_s)) <= self.settle_max_vx_m_s
                yaw_quiet = est_wz_rad_s is None or abs(float(est_wz_rad_s)) <= self.settle_max_wz_rad_s
                sym_ok = lr_joint_asym_rad is None or float(lr_joint_asym_rad) <= self.settle_max_lr_asym_rad
                settled = (
                    self.time_in_state_s >= self.settle_min_s
                    and speed_quiet
                    and yaw_quiet
                    and sym_ok
                )
                timed_out = self.time_in_state_s >= self.settle_timeout_s
                if settled or timed_out:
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


SLOPE_CLASS_NAMES = ("downhill", "flat", "uphill")


class LearnedTerrainEstimator:
    """Pure-NumPy online inference wrapper for Stage 3B terrain_estimator.json (v1/v2/v3)."""

    def __init__(
        self,
        json_path: Path,
        *,
        ema_alpha: float = 0.15,
        rough_high: float | None = None,
        flat_low: float | None = None,
        uphill_high: float = 0.65,
        uphill_flat_low: float = 0.25,
        downhill_high: float = 0.55,
        rough_confirm_steps: int = 12,
        flat_confirm_steps: int = 25,
        slope_confirm_steps: int = 8,
    ):
        doc = json.loads(Path(json_path).read_text(encoding="utf-8"))
        self.schema = doc.get("schema")
        if self.schema not in (
            "terrain_estimator_mlp_v1",
            "terrain_estimator_mlp_v2",
            "terrain_estimator_mlp_v3",
        ):
            raise ValueError(f"Unsupported terrain estimator schema: {self.schema!r}")
        self.mean = np.asarray(doc["mean"], dtype=np.float32)
        self.std = np.asarray(doc["std"], dtype=np.float32)
        self.clip = float(doc.get("clip", 10.0))
        self.layers = [
            (
                layer["activation"],
                np.asarray(layer["kernel"], dtype=np.float32),
                np.asarray(layer["bias"], dtype=np.float32),
            )
            for layer in doc["layers"]
        ]
        is_v3 = self.schema == "terrain_estimator_mlp_v3"
        self.ema_alpha = float(ema_alpha)
        self.rough_high = float(0.76 if rough_high is None and is_v3 else (0.65 if rough_high is None else rough_high))
        self.flat_low = float(0.26 if flat_low is None and is_v3 else (0.15 if flat_low is None else flat_low))
        self.uphill_high = float(uphill_high)
        self.uphill_flat_low = float(uphill_flat_low)
        self.downhill_high = float(downhill_high)
        self.rough_confirm_steps = int(rough_confirm_steps)
        self.flat_confirm_steps = int(flat_confirm_steps)
        self.slope_confirm_steps = int(slope_confirm_steps)
        self.reset()

    def reset(self) -> None:
        self._last_mode: str | None = None
        self._prob_ema: float | None = None
        self._slope_ema: float | None = None
        self._slope_probs_ema: np.ndarray | None = None
        self._rough_streak = 0
        self._flat_streak = 0
        self._downhill_streak = 0
        self._uphill_streak = 0

    def _forward_logits(self, x_raw: np.ndarray) -> np.ndarray:
        x = np.clip((x_raw - self.mean) / self.std, -self.clip, self.clip)
        for act, kernel, bias in self.layers:
            x = x @ kernel + bias
            if act == "elu":
                x = np.where(x >= 0.0, x, np.expm1(x))
        return np.asarray(x, dtype=np.float64)

    def update(
        self,
        history_20x36: np.ndarray,
        action_scale: np.ndarray,
        *,
        mode: str,
        cmd_vx: float,
    ) -> dict:
        del action_scale
        if mode not in ("walk", "roll"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        hist = np.asarray(history_20x36, dtype=np.float32)
        if hist.shape != (20, 36):
            raise ValueError(f"Expected (20, 36) history, got {hist.shape}")
        if self._last_mode is not None and self._last_mode != mode:
            self._prob_ema = None
            self._slope_ema = None
            self._slope_probs_ema = None
            self._rough_streak = 0
            self._flat_streak = 0
            self._downhill_streak = 0
            self._uphill_streak = 0
        self._last_mode = mode

        feat = np.concatenate(
            [
                hist.reshape(-1),
                np.array([1.0 if mode == "walk" else 0.0, 1.0 if mode == "roll" else 0.0, float(cmd_vx)], dtype=np.float32),
            ]
        )
        out = self._forward_logits(feat)
        logit_rough = float(np.clip(out[0], -30.0, 30.0))
        p_rough_raw = 1.0 / (1.0 + math.exp(-logit_rough))

        if self.schema == "terrain_estimator_mlp_v3":
            slope_logits = np.clip(out[1:4], -30.0, 30.0)
            shifted = slope_logits - float(np.max(slope_logits))
            exp_s = np.exp(shifted)
            slope_probs_raw = (exp_s / np.sum(exp_s)).astype(np.float64)
            if self._prob_ema is None or self._slope_probs_ema is None:
                self._prob_ema = p_rough_raw
                self._slope_probs_ema = slope_probs_raw
            else:
                self._prob_ema = (1.0 - self.ema_alpha) * self._prob_ema + self.ema_alpha * p_rough_raw
                self._slope_probs_ema = (1.0 - self.ema_alpha) * self._slope_probs_ema + self.ema_alpha * slope_probs_raw
            p_downhill, p_flat_slope, p_uphill = (float(v) for v in self._slope_probs_ema)
            slope_idx = int(np.argmax(self._slope_probs_ema))
            slope_class = SLOPE_CLASS_NAMES[slope_idx]
            if p_downhill >= self.downhill_high:
                self._downhill_streak += 1
                self._uphill_streak = 0
            elif p_uphill >= self.uphill_high:
                self._uphill_streak += 1
                self._downhill_streak = 0
            else:
                self._downhill_streak = 0
                self._uphill_streak = 0
            downhill_confirmed = self._downhill_streak >= self.slope_confirm_steps
            uphill_confirmed = self._uphill_streak >= self.slope_confirm_steps
            unrollable_score = max(self._prob_ema, p_uphill)
            unrollable_hit = (self._prob_ema >= self.rough_high) or (p_uphill >= self.uphill_high)
            rollable_hit = (self._prob_ema <= self.flat_low) and (p_uphill <= self.uphill_flat_low)
            pred_mm = 0.0
            # Coarse directional proxy kept only so legacy telemetry plots don't crash
            pred_slope_proxy = 5.0 * (p_uphill - p_downhill)
        else:
            pred_mm = float(out[1]) * 30.0
            pred_slope_deg = float(out[2]) * 10.0 if out.shape[0] >= 3 else 0.0
            if self._prob_ema is None:
                self._prob_ema = p_rough_raw
                self._slope_ema = pred_slope_deg
            else:
                self._prob_ema = (1.0 - self.ema_alpha) * self._prob_ema + self.ema_alpha * p_rough_raw
                self._slope_ema = (1.0 - self.ema_alpha) * self._slope_ema + self.ema_alpha * pred_slope_deg
            pred_slope_proxy = float(self._slope_ema)
            if pred_slope_proxy <= -2.2:
                slope_class = "downhill"
                p_downhill, p_flat_slope, p_uphill = 1.0, 0.0, 0.0
            elif pred_slope_proxy >= 2.2:
                slope_class = "uphill"
                p_downhill, p_flat_slope, p_uphill = 0.0, 0.0, 1.0
            else:
                slope_class = "flat"
                p_downhill, p_flat_slope, p_uphill = 0.0, 1.0, 0.0
            downhill_confirmed = slope_class == "downhill"
            uphill_confirmed = slope_class == "uphill"
            unrollable_score = float(self._prob_ema)
            unrollable_hit = self._prob_ema >= self.rough_high
            rollable_hit = self._prob_ema <= self.flat_low

        if unrollable_hit:
            self._rough_streak += 1
            self._flat_streak = 0
        elif rollable_hit:
            self._flat_streak += 1
            self._rough_streak = 0
        else:
            self._rough_streak = 0
            self._flat_streak = 0

        rough_confirmed = self._rough_streak >= self.rough_confirm_steps
        flat_confirmed = self._flat_streak >= self.flat_confirm_steps
        trigger_source = "none"
        if rough_confirmed:
            if self.schema == "terrain_estimator_mlp_v3" and p_uphill >= self.uphill_high and p_uphill > self._prob_ema:
                trigger_source = f"{mode}_uphill"
            else:
                trigger_source = f"{mode}_rough" if self.schema == "terrain_estimator_mlp_v3" else f"{mode}_learned"
        return {
            "mode": mode,
            "schema": self.schema,
            "roughness_score": float(unrollable_score),
            "p_rough": float(self._prob_ema),
            "p_rough_raw": float(p_rough_raw),
            "p_downhill": float(p_downhill),
            "p_flat_slope": float(p_flat_slope),
            "p_uphill": float(p_uphill),
            "slope_class": slope_class,
            "downhill_confirmed": bool(downhill_confirmed),
            "uphill_confirmed": bool(uphill_confirmed),
            "surface_rough_confirmed": bool(self._prob_ema >= self.rough_high and rough_confirmed),
            "pred_rough_mm": float(pred_mm),
            "pred_signed_slope_deg": float(pred_slope_proxy),
            "bump_score": float(self._prob_ema),
            "stall_score": float(unrollable_score) if mode == "roll" else 0.0,
            "rough_streak": int(self._rough_streak),
            "flat_streak": int(self._flat_streak),
            "rough_confirmed": bool(rough_confirmed),
            "flat_confirmed": bool(flat_confirmed),
            "trigger_source": trigger_source,
        }
