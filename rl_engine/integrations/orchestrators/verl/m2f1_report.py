# SPDX-License-Identifier: Apache-2.0
"""Check retained M2F-1 receipts; CPU checks are not independent GPU execution."""

import argparse
import json
import math
import struct
from pathlib import Path

from .generated_batches import request_seed
from .m2f1 import recipe_profile, validate_actor_placement, validate_rollout_receipts
from .plugin_launch import load_profile


_PREFIX_CACHE_ARG = "actor_rollout_ref.rollout.enable_prefix_caching"
_RUN_OUTPUT_ARGS = {
    "ray_kwargs.ray_init.runtime_env.env_vars.RLK_PLUGIN_OUTPUT",
    "ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH",
    "trainer.default_local_dir",
}


def validate_prefix_cache_baseline(directory, trial_argv, steps):
    root = Path(directory)
    launch = json.loads((root / "launch.json").read_text())
    if (
        launch.get("prefix_cache_trial", False)
        or launch["steps"] != steps
        or not all(
            launch.get(key) is True
            for key in (
                "record_raw_data",
                "fixed_data_order",
                "per_request_seed",
                "deterministic_batch_order",
            )
        )
    ):
        raise ValueError("prefix cache baseline must be a matched cache-off raw recording")
    baseline_argv = launch["argv"]
    if any(
        arg.startswith(f"{_PREFIX_CACHE_ARG}=") and arg != f"{_PREFIX_CACHE_ARG}=false"
        for arg in baseline_argv
    ):
        raise ValueError("prefix cache baseline must have caching disabled")

    def comparable(argv):
        ignored = _RUN_OUTPUT_ARGS | {_PREFIX_CACHE_ARG}
        return [arg for arg in argv if arg.partition("=")[0] not in ignored]

    if comparable(baseline_argv) != comparable(trial_argv):
        raise ValueError("prefix cache trial differs from baseline outside cache and output")
    verify_run(root, measured=steps)


def _raw_fp32_bytes(scores):
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("prefix cache comparison requires finite raw FP32 logprobs")
    return struct.pack(f"<{len(scores)}f", *scores)


def validate_prefix_cache_benchmark(directory, argv):
    """Return the attested runtime of a matching, successfully qualified cache-on run."""
    root = Path(directory)
    launch = json.loads((root / "launch.json").read_text())
    report = json.loads((root / "qualification.json").read_text())
    if (
        launch.get("prefix_cache_trial") is not True
        or launch.get("record_raw_data") is not True
        or report["status"] != "RECEIPTS_VERIFIED"
        or report["mismatch_count"] != 0
        or report["effective_updates"] != launch["steps"]
        or report.get("prefix_cache", {}).get("cached_prompt_tokens", 0) <= 0
        or not launch.get("runtime")
    ):
        raise ValueError("prefix cache benchmark requires a verified cache-on run with real hits")

    ignored = _RUN_OUTPUT_ARGS | {
        "trainer.total_training_steps",
        "ray_kwargs.ray_init.runtime_env.env_vars.RLK_PLUGIN_RECORD",
        "+actor_rollout_ref.rollout.agent.agent_loop_manager_class",
    }

    def comparable(command):
        return [arg for arg in command if arg.partition("=")[0] not in ignored]

    if comparable(launch["argv"]) != comparable(argv):
        raise ValueError("prefix cache benchmark settings differ from the qualified run")
    return launch["runtime"]


def compare_prefix_cache_trial(baseline, trial):
    """Require cross-run parity as well as the within-run Actor/Rollout check."""
    left, right = Path(baseline), Path(trial)
    launch = json.loads((right / "launch.json").read_text())
    profile = load_profile(launch["profile"])
    world = profile["actor"]["pp"] * profile["actor"]["dense_dp"]
    hit_tokens = matched_samples = 0
    hit_after_update = False

    def read(root, name):
        return json.loads((root / name).read_text())

    for version in range(launch["steps"] + 1):
        name = f"policy-v{version}.json"
        if read(left, name)["manifest"] != read(right, name)["manifest"]:
            raise ValueError(f"prefix cache trial policy tensor mismatch at v{version}")
        if version == launch["steps"]:
            break
        batch = f"v{version}-generate/generated-batch.json"
        before = {s["sample_key"]: s for s in read(left, batch)["samples"]}
        after = {s["sample_key"]: s for s in read(right, batch)["samples"]}
        if before.keys() != after.keys():
            raise ValueError(f"prefix cache trial sample keys differ at v{version}")
        for key, sample in after.items():
            reference = before[key]
            if (
                any(
                    sample[field] != reference[field]
                    for field in ("seed", "prompt_ids", "response_ids", "response_mask")
                )
                or _raw_fp32_bytes(sample["rollout_logprobs"])
                != _raw_fp32_bytes(reference["rollout_logprobs"])
            ):
                raise ValueError(f"prefix cache token or FP32 logprob mismatch: v{version}/{key}")
            if reference.get("num_cached_tokens") not in (None, 0):
                raise ValueError("cache-off baseline reported cached tokens")
            hits = sample.get("num_cached_tokens")
            if type(hits) is not int or not 0 <= hits <= len(sample["prompt_ids"]):
                raise ValueError(f"missing or invalid cache-hit count: v{version}/{key}")
            hit_tokens += hits
            hit_after_update |= version > 0 and hits > 0
            matched_samples += 1
        for rank in range(world):
            order = f"micro-batch-order-rank{rank}-v{version + 1}.json"
            if read(left, order) != read(right, order):
                raise ValueError(f"prefix cache trial micro-batch order differs: {order}")
            grads = f"actor-gradients-rank{rank}-v{version + 1}.json"
            before_hashes = {k: v["sha256"] for k, v in read(left, grads).items()}
            after_hashes = {k: v["sha256"] for k, v in read(right, grads).items()}
            if before_hashes != after_hashes:
                raise ValueError(f"prefix cache trial gradient mismatch: {grads}")
    if not hit_after_update:
        raise ValueError("prefix cache trial did not observe any cache hit after a weight update")
    return dict(matched_samples=matched_samples, cached_prompt_tokens=hit_tokens)


def validate_readbacks(receipts, policy, rollout=None):
    version, manifest = policy["weight_version"], policy["manifest"]
    rollout = rollout or recipe_profile()["rollout"]
    validate_rollout_receipts(receipts, version, rollout)
    ordered = {(r["engine"], r["tp_rank"]): r for r in receipts}
    for r in receipts:
        if r["checkpoint"] != policy["checkpoint"]:
            raise ValueError("Rollout checkpoint identity differs from Actor")
        if set(r["verified_original_tensors"]) != set(manifest):
            raise ValueError("Rollout worker did not verify the complete export")
    for name, spec in manifest.items():
        partitions = []
        for tp in range(rollout["tp"]):
            left = ordered[0, tp]["verified_original_tensors"][name]
            for engine in range(1, rollout["instances"]):
                right = ordered[engine, tp]["verified_original_tensors"][name]
                for key in ("shape", "dtype", "sha256", "tp_partition", "logical_sha256"):
                    if left.get(key) != right.get(key):
                        raise ValueError(f"Rollout engines disagree on {name}, TP{tp}")
            if left["dtype"] != spec["dtype"]:
                raise ValueError(f"Rollout dtype differs: {name}")
            part = left.get("tp_partition")
            if part is None:
                if any(left[k] != spec[k] for k in ("shape", "dtype", "sha256")):
                    raise ValueError(f"replicated readback differs: {name}")
            else:
                if (
                    part["axis"] != 0
                    or part["logical_shape"] != spec["shape"]
                    or left["logical_sha256"] != spec["sha256"]
                    or left["shape"] != [part["stop"] - part["start"], *spec["shape"][1:]]
                ):
                    raise ValueError(f"invalid TP readback partition: {name}")
                partitions.append((part["start"], part["stop"]))
        if partitions:
            if (
                len(partitions) != rollout["tp"]
                or partitions[0][0] != 0
                or partitions[-1][1] != spec["shape"][0]
                or any(a >= b for a, b in partitions)
                or any(a[1] != b[0] for a, b in zip(partitions, partitions[1:], strict=False))
            ):
                raise ValueError(f"TP readback does not cover original tensor: {name}")


def validate_raw_records(root, profile, version, last_stage_ranks, seeded=True, all_ranks=()):
    """The raw data a later comparison needs must exist in the run directory, not only summaries."""
    grpo = profile["grpo"]
    batch = json.loads((root / f"v{version - 1}-generate" / "generated-batch.json").read_text())
    samples = batch["samples"]
    expected = grpo["train_batch_prompts"] * grpo["responses_per_prompt"]
    if batch["weight_version"] != version - 1 or len(samples) != expected:
        raise ValueError(f"generated batch for v{version - 1} must hold {expected} samples")
    if len({s["sample_key"] for s in samples}) != expected:
        raise ValueError("sample keys are not unique")
    if any(
        s["seed"] != (request_seed(s["sample_index"], s["rollout_n"]) if seeded else None)
        for s in samples
    ):
        raise ValueError("recorded seeds differ from the launch mode")
    for sample in samples:
        logprobs = sample["rollout_logprobs"]
        if (
            not sample["prompt_ids"]
            or not sample["response_ids"]
            or logprobs is None
            or len(logprobs) != len(sample["response_ids"])
            or sample["raw_reward"] is None
            or len(sample["engine_index"]) != 1
            or not 0 <= sample["engine_index"][0] < profile["rollout"]["instances"]
        ):
            raise ValueError(f"incomplete raw generated sample: {sample['id']}")
    for rank in all_ranks:
        gradients = json.loads((root / f"actor-gradients-rank{rank}-v{version}.json").read_text())
        if not gradients or any(
            entry is None or not entry["sha256"] or not math.isfinite(entry["l2_norm"])
            for entry in gradients.values()
        ):
            raise ValueError(f"missing or unreadable gradient hashes on rank {rank}")
        order = json.loads((root / f"micro-batch-order-rank{rank}-v{version}.json").read_text())
        if not order or any(call["rows"] <= 0 for call in order):
            raise ValueError(f"missing micro-batch order on rank {rank}")
    for rank in last_stage_ranks:
        calls = json.loads((root / f"native-loss-rank{rank}-v{version}.json").read_text())
        if not calls or any(not math.isfinite(c["value"]) for c in calls):
            raise ValueError(f"missing or nonfinite micro-batch losses on rank {rank}")
        if not (root / f"update-forward-rank{rank}-v{version}-micro0.pt").is_file():
            raise ValueError(f"missing update-forward tensors on rank {rank}")


def hbm_samples_status(root, node_ips):
    """VERIFIED, MISSING or INVALID for the HBM sampler's files, one ``hbm-<node ip>.jsonl`` per node.

    MISSING: a file is absent or has no records. INVALID: a file cannot be read, a record is not a JSON object,
    a record carries an error, or no record names a phase. INVALID wins over MISSING. This never raises: the sampler
    is a debug aid and its files must not decide whether a finished run gets its report.
    """  # noqa: E501
    missing, invalid = [], []
    for ip in node_ips:
        path = root / f"hbm-{ip}.jsonl"
        try:
            if not path.is_file():
                missing.append(f"{path.name} is absent")
                continue
            lines = [line for line in path.read_text().splitlines() if line.strip()]
            records = [json.loads(line) for line in lines]
        except (OSError, ValueError) as error:
            invalid.append(f"{path.name} is unreadable: {type(error).__name__}: {error}")
            continue
        if not records:
            missing.append(f"{path.name} has no records")
        elif not all(isinstance(record, dict) for record in records):
            invalid.append(f"{path.name} has a record that is not a JSON object")
        elif any("error" in record for record in records):
            invalid.append(f"{path.name} has an error record")
        elif not any(record.get("phases") for record in records):
            invalid.append(f"{path.name} has no record with phase names")
    if invalid:
        return dict(status="INVALID", reason="; ".join(invalid + missing))
    if missing:
        return dict(status="MISSING", reason="; ".join(missing))
    return dict(status="VERIFIED")


def verify_run(directory, *, warmup=0, measured=3):
    root = Path(directory)

    def read(name):
        return json.loads((root / name).read_text())

    launch = read("launch.json")
    profile = load_profile(launch.get("profile", "M2F-1"))
    record = launch.get("record_raw_data", False)
    rollout, actor_shape = profile["rollout"], profile["actor"]
    world = actor_shape["pp"] * actor_shape["dense_dp"]
    last_stage = world - actor_shape["dense_dp"]
    steps = launch["steps"]
    if warmup < 0 or measured < 3 or warmup + measured > steps:
        raise ValueError("require at least three measured updates after the requested warmup")
    placement = read("actor-placement.json")["ranks"]
    validate_actor_placement(placement, launch["node_ips"], profile)
    placements = {r["rank"]: r for r in placement}
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    by_step = {r["step"]: r["data"] for r in metrics}
    summaries = []
    for version in range(steps + 1):
        policy = read(f"policy-v{version}.json")
        if policy["weight_version"] != version:
            raise ValueError("stale policy manifest")
        receipts = [
            read(f"rollout-engine{e}-tp{t}-v{version}.json")
            for e in range(rollout["instances"])
            for t in range(rollout["tp"])
        ]
        validate_readbacks(receipts, policy, rollout)
        if record and any(r.get("gpu_memory_utilization") is None for r in receipts):
            raise ValueError("Rollout receipt lacks gpu_memory_utilization")
        for r in receipts:
            node, gpu = rollout["engine_rank_map"][r["engine"]][r["tp_rank"]]
            actor = placements[node * profile["hardware"]["gpus_per_node"] + gpu]
            if any(r[k] != actor[k] for k in ("runtime", "node_ip", "physical_gpu")) or any(
                r["device"].get(k) != actor["device"].get(k)
                for k in ("pci_bus_id", "architecture", "device_name")
            ):
                raise ValueError("Rollout readback placement/runtime differs from Actor")
        if version == 0:
            continue
        actors = [read(f"actor-rank{rank}-v{version}.json") for rank in range(world)]
        for rank, actor in enumerate(actors):
            if (
                actor["rank"] != rank
                or actor["weight_version"] != version
                or actor["placement"] != placements[rank]
                or not actor["gradients_finite"]
                or not actor["gradients_nonzero"]
                or not actor["changed_parameters"]
            ):
                raise ValueError("ineffective or unverified native optimizer update")
        if record:
            if any(
                not math.isfinite(a["grad_norm_before_clipping"]) or not a["timers"] for a in actors
            ):
                raise ValueError("missing gradient norm or timers in an Actor receipt")
            validate_raw_records(
                root,
                profile,
                version,
                range(last_stage, world),
                launch.get("per_request_seed", True),
                range(world),
            )
        parity = [p for a in actors[last_stage:] for p in a["parity"]]
        if (
            any(not a["parity"] for a in actors[last_stage:])
            or not parity
            or any(
                p["compared_tokens"] <= 0
                or p["mismatch_count"] != 0
                or p["mean_abs_logprob_diff"] != 0
                for p in parity
            )
            or not sum(p["nonzero_advantages"] for p in parity)
        ):
            raise ValueError("missing/nonzero raw FP32 parity or zero GRPO advantages")
        values = by_step[version]
        times = {k: v for k, v in values.items() if k.startswith("timing_s/")}
        numeric = [
            values["perf/throughput"],
            values["perf/time_per_step"],
            *times.values(),
            *(r["sync_seconds"] for r in receipts),
        ]
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in numeric):
            raise ValueError("missing/invalid native performance metrics")
        peaks = [a["peak_allocated_bytes"] for a in actors + receipts]
        if min(peaks) <= 0:
            raise ValueError("missing GPU peak memory")
        summaries.append(
            dict(
                step=version,
                compared_tokens=sum(p["compared_tokens"] for p in parity),
                tokens_per_second=values["perf/throughput"] * world,
                step_seconds=values["perf/time_per_step"],
                phase_seconds=times,
                sync_max_seconds=max(r["sync_seconds"] for r in receipts),
                peak_allocated_bytes=max(peaks),
            )
        )
    hbm = hbm_samples_status(root, launch["node_ips"]) if record else None
    selected = summaries[warmup : warmup + measured]
    report = dict(
        status="RECEIPTS_VERIFIED",
        effective_updates=steps,
        mismatch_count=0,
        mean_abs_logprob_diff=0.0,
        warmup=warmup,
        measured=measured,
        steps=selected,
        amd_historical_comparison="NOT_RUN: matched AMD run artifacts unavailable",
        note="Receipt consistency checks; retain native logs and review on AMD hardware.",
    )
    if hbm is not None:
        report["hbm_samples"] = hbm
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--measured", type=int, default=3)
    args = parser.parse_args()
    report = verify_run(args.directory, warmup=args.warmup, measured=args.measured)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
