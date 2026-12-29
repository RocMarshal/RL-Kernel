# SPDX-License-Identifier: Apache-2.0
"""Measure DSV4 rollout prefix-cache A/B on a dedicated ROCm Ray cluster."""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

from rl_engine.integrations.orchestrators.verl.m2f1_report import verify_run


def _read(path):
    return json.loads(path.read_text())


def _latency(samples):
    ordered = sorted(samples)
    return {
        "mean": statistics.mean(ordered),
        "p50": statistics.median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def _metrics(steps):
    generation = [step["phase_seconds"]["timing_s/gen"] for step in steps]
    step_seconds = [step["step_seconds"] for step in steps]
    if min(generation + step_seconds) <= 0:
        raise ValueError("benchmark requires positive generation and step timings")
    response_tokens = sum(step["compared_tokens"] for step in steps)
    return {
        "rollout_seconds": _latency(generation),
        "step_seconds": _latency(step_seconds),
        "response_tokens": response_tokens,
        "rollout_response_tokens_per_second": response_tokens / sum(generation),
        "peak_allocated_gib": max(step["peak_allocated_bytes"] for step in steps) / (1 << 30),
        "raw_steps": steps,
    }


def _compare(baseline, candidate, qualified, *, warmup, measured):
    baseline_launch, candidate_launch = (
        _read(path / "launch.json") for path in (baseline, candidate)
    )
    if baseline_launch["runtime"] != candidate_launch["runtime"]:
        raise ValueError("benchmark arms used different runtime or inputs")
    qualified_manifest = _read(qualified / "policy-v0.json")["manifest"]
    for version in range(warmup + measured + 1):
        name = f"policy-v{version}.json"
        left = _read(baseline / name)["manifest"]
        right = _read(candidate / name)["manifest"]
        if left != right or (version == 0 and left != qualified_manifest):
            raise ValueError(f"benchmark policy tensors differ at v{version}")

    off, on = (
        verify_run(path, warmup=warmup, measured=measured)["steps"]
        for path in (baseline, candidate)
    )
    if [s["compared_tokens"] for s in off] != [s["compared_tokens"] for s in on]:
        raise ValueError("benchmark arms processed different response token counts per step")
    off, on = _metrics(off), _metrics(on)
    values = {
        "rollout_p50_seconds": (off["rollout_seconds"]["p50"], on["rollout_seconds"]["p50"]),
        "rollout_p95_seconds": (off["rollout_seconds"]["p95"], on["rollout_seconds"]["p95"]),
        "step_p50_seconds": (off["step_seconds"]["p50"], on["step_seconds"]["p50"]),
        "step_p95_seconds": (off["step_seconds"]["p95"], on["step_seconds"]["p95"]),
        "response_tokens_per_second": (
            off["rollout_response_tokens_per_second"],
            on["rollout_response_tokens_per_second"],
        ),
        "peak_allocated_gib": (off["peak_allocated_gib"], on["peak_allocated_gib"]),
    }
    # Positive changes mean the metric increased, including latency and memory regressions.
    change = {
        key: {"absolute": after - before, "percent": 100 * (after - before) / before}
        for key, (before, after) in values.items()
    }
    return {"cache_off": off, "cache_on": on, "cache_on_minus_off": change}


def _launcher_args(launch, steps):
    settings = {}
    for arg in launch["argv"][7:]:
        key, value = arg.split("=", 1)
        settings[key] = json.loads(value)
    revision_key = "ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_COMMIT"
    if os.environ.get("RL_KERNEL_COMMIT") != settings[revision_key]:
        raise ValueError("RL_KERNEL_COMMIT differs from the qualified run")
    [train], [validation] = settings["data.train_files"], settings["data.val_files"]
    args = [
        sys.executable,
        "-m",
        "rl_engine.integrations.orchestrators.verl.plugin_launch",
        "--profile", launch["profile"],
        "--checkpoint", settings["actor_rollout_ref.model.path"],
        "--train", train,
        "--validation", validation,
        "--node-ips", ",".join(launch["node_ips"]),
        "--ray-address", settings["ray_kwargs.ray_init.address"],
        "--learning-rate", str(settings["actor_rollout_ref.actor.optim.lr"]),
        "--weight-decay", str(settings["actor_rollout_ref.actor.optim.weight_decay"]),
        "--steps", str(steps),
        "--fixed-data-order",
    ]
    if launch.get("lr_decay_style") is not None:
        args.extend(("--lr-decay-style", launch["lr_decay_style"]))
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualified-run", type=Path, required=True, help="cache-on E2E output")
    parser.add_argument("--output", type=Path, required=True, help="new directory on shared storage")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--measured", type=int, default=20)
    parser.add_argument("--on-first", action="store_true", help="reverse the A/B order")
    args = parser.parse_args()
    if args.warmup < 0 or args.measured < 3:
        parser.error("warmup must be nonnegative and measured must be at least three")
    if not args.output.is_absolute() or args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a fresh absolute directory with an existing parent")

    qualified = args.qualified_run.resolve()
    launch = _read(qualified / "launch.json")
    qual = _read(qualified / "qualification.json")
    if (
        launch.get("prefix_cache_trial") is not True
        or qual.get("status") != "RECEIPTS_VERIFIED"
        or qual.get("mismatch_count") != 0
        or qual.get("prefix_cache", {}).get("cached_prompt_tokens", 0) <= 0
    ):
        parser.error("--qualified-run must be a verified cache-on run with actual cache hits")
    if not os.environ.get("RL_KERNEL_COMMIT"):
        parser.error("set RL_KERNEL_COMMIT to the same verified revision as the qualification run")

    command = _launcher_args(launch, args.warmup + args.measured)
    args.output.mkdir()
    baseline, candidate = args.output / "cache-off", args.output / "cache-on"
    order = (candidate, baseline) if args.on_first else (baseline, candidate)
    for path in order:
        extra = ["--prefix-cache-qualified-run", str(qualified)] if path == candidate else []
        log = args.output / f"{path.name}.log"
        print(f"Running {path.name}; log: {log}", flush=True)
        with log.open("w") as stream:
            subprocess.run(
                [*command, "--output", str(path), *extra],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
    report = _compare(baseline, candidate, qualified, warmup=args.warmup, measured=args.measured)
    report.update(
        profile=launch["profile"],
        order=[path.name for path in order],
        warmup=args.warmup,
        measured=args.measured,
        qualified_run=str(qualified),
        qualification_cached_prompt_tokens=qual["prefix_cache"]["cached_prompt_tokens"],
        note="Cache hits are from qualification. Peak memory is PyTorch allocated, not device HBM.",
    )
    path = args.output / "benchmark.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
