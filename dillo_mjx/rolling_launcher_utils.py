"""Shared subprocess and CLI helpers for rolling cloud continuation launchers."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import zipfile


TASK_KEYS = (
    "controller",
    "geometry",
    "forward_command_min_m_s",
    "forward_command_max_m_s",
    "turn_command_min_rad_s",
    "turn_command_max_rad_s",
    "turn_command_straight_fraction",
    "command_interval_s",
    "steering_calibration",
    "episode_length",
    "snapshot_warmup_min_steps",
    "snapshot_warmup_max_steps",
)


def options(saved, keys):
    result = []
    for key in keys:
        if saved.get(key) is not None:
            result += ["--" + key.replace("_", "-"), str(saved[key])]
    return result


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _default_num_devices(saved_devices: int) -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        count = len([item for item in visible.split(",") if item.strip()])
        if count > 0:
            return min(int(saved_devices), count)
    try:
        import jax

        count = int(jax.local_device_count())
        if count > 0:
            return min(int(saved_devices), count)
    except Exception:
        pass
    return int(saved_devices)


def run(command, log_path):
    print("[cloud command] " + " ".join(command), flush=True)
    env = dict(os.environ)
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if status:
        raise subprocess.CalledProcessError(status, command)


def run_logged(command, log):
    print(shlex.join(command), flush=True)
    with log.open("x", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
            status = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if status:
        raise subprocess.CalledProcessError(status, command)


def bundle_reports(out):
    target = out.with_name(out.name + "_diagnostics.zip")
    temporary = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob("*")):
            if (
                path.is_file()
                and (
                    path.suffix in (".json", ".csv", ".log", ".npz", ".py")
                    or path.name.endswith("_diagnostics.zip")
                )
                and not any(
                    p in ("ppo_checkpoint", "checkpoints", "ppo_checkpoints")
                    for p in path.relative_to(out).parts
                )
                and path.name
                not in (
                    "student_rtneural.json",
                    "controller_config.json",
                    "evaluation_snapshots.npz",
                )
            ):
                archive.write(path, path.relative_to(out.parent))
    temporary.replace(target)
    print(f"[diagnostics] {target}", flush=True)


def distill_command(
    saved,
    checkpoint,
    out,
    *,
    seed,
    evaluation,
    chunk_steps,
    snapshot_cache=None,
    num_devices=None,
):
    devices = (
        int(num_devices)
        if num_devices is not None
        else _default_num_devices(saved["num_devices"])
    )
    command = [
        sys.executable,
        "-u",
        "-m",
        "scripts.train_mjx_3d_roll_distillation",
        "--teacher-source",
        "cem",
        "--command-conditioned",
        "--random-cem-snapshots",
        "--restore-student",
        str(checkpoint),
        "--out",
        str(out),
        "--record-diagnostics",
    ]
    command += options(
        saved,
        TASK_KEYS
        + (
            "preset",
            "envs",
            "eval_envs",
            "eval_seed",
            "minimum_closed_loop_turns",
            "memory_fraction",
            "mujoco_gl",
            "velocity_loss_weight",
        ),
    )
    command += ["--num-devices", str(devices)]
    command += [
        "--hidden-layers",
        *map(str, saved["hidden_layers"]),
        "--seed",
        str(seed),
        "--log-every",
        "100",
    ]
    environment_seed = saved.get("eval_environment_seed")
    if environment_seed is None:
        environment_seed = saved["seed"]
    command += ["--eval-environment-seed", str(environment_seed)]
    if snapshot_cache is not None:
        command += ["--eval-snapshot-cache", str(snapshot_cache)]
    if not saved.get("teacher_explicit_phase_observation", True):
        command.append("--no-teacher-explicit-phase-observation")
    if evaluation:
        command.append("--eval-only")
    else:
        command += [
            "--dagger-snapshot-sampling",
            "low_speed_focus",
            "--dagger-steps",
            str(chunk_steps),
            "--dagger-learning-rate",
            "0.00002",
            "--dagger-teacher-start-probability",
            "0.10",
            "--dagger-teacher-end-probability",
            "0",
            "--snapshot-pool-refresh-steps",
            "250",
        ]
    return command


def ppo_command(saved, selected, out, stage, *, num_devices=None):
    devices = (
        int(num_devices)
        if num_devices is not None
        else _default_num_devices(saved["num_devices"])
    )
    command = [
        sys.executable,
        "-u",
        "-m",
        "scripts.train_mjx_3d_roll_student_dr_ppo",
        str(selected),
        "--command-conditioned",
        "--rolling-snapshots",
    ]
    command += options(
        saved,
        TASK_KEYS
        + ("preset", "envs", "eval_envs", "memory_fraction", "mujoco_gl"),
    )
    command += [
        "--max-devices",
        str(devices),
        "--hidden-layers",
        *map(str, saved["hidden_layers"]),
        "--minimum-success-turns",
        str(saved["minimum_closed_loop_turns"]),
        "--snapshot-pool-size",
        "2048",
        "--eval-snapshot-pool-size",
        "1024",
        "--snapshot-sampling",
        "uniform",
        "--dr-strength",
        "0",
        "--observation-noise-scale",
        "1",
        "--fixed-eval-observation-noise-scale",
        "0",
        "--fixed-eval-envs",
        str(saved["eval_envs"]),
        "--fixed-eval-seed",
        str(saved["eval_seed"]),
        "--seed",
        str(saved["seed"] + 1000),
        "--student-anchor-weight",
        "0",
        "--initial-policy-std",
        "0.02",
        "--entropy-cost",
        "0",
        "--discounting",
        "0.99",
        "--reward-scaling",
        "1",
        "--batch-size",
        "256",
        "--num-minibatches",
        "8",
        "--unroll-length",
        "20",
        "--clipping-epsilon",
        "0.05",
        "--max-grad-norm",
        "0.5",
        "--training-metrics-steps",
        "40960",
        "--stop-success-drop",
        "0.05",
        "--out",
        str(out / stage),
    ]
    if stage == "critic":
        command += [
            "--critic-only",
            "--steps",
            "409600",
            "--num-evals",
            "11",
            "--learning-rate",
            "0.0001",
            "--updates-per-batch",
            "2",
        ]
    else:
        command += [
            "--restore-ppo",
            str(out / "critic" / "params_final"),
            "--steps",
            "819200",
            "--num-evals",
            "21",
            "--updates-per-batch",
            "1",
            "--learning-rate",
            "0.000003",
            "--learning-rate-schedule",
            "adaptive_kl",
            "--desired-kl",
            "0.01",
            "--min-learning-rate",
            "0.0000001",
            "--max-learning-rate",
            "0.000003",
        ]
    return command
