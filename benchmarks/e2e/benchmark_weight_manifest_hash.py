# SPDX-License-Identifier: Apache-2.0
"""Compare legacy and bulk manifest SHA-256: python -m benchmarks.e2e.benchmark_weight_manifest_hash."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch

from rl_engine.integrations.common.weights import _tensor_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--mib", type=int, default=32)
    parser.add_argument("--tensors", type=int, default=1, help="tensor count within --mib total")
    parser.add_argument("--layout", choices=("contiguous", "mixed"), default="contiguous")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, help="write the raw samples and summary as JSON")
    args = parser.parse_args()
    if min(args.mib, args.repeats, args.tensors) < 1 or args.warmup < 0:
        parser.error("positive size, tensor count and repeats; nonnegative warmup required")
    if args.device == "cuda" and (torch.version.hip or not torch.cuda.is_available()):
        parser.error("requires NVIDIA CUDA; use --device cpu for a host-only comparison")
    total_bytes = args.mib << 20
    if total_bytes % (4 * args.tensors):
        parser.error("--mib must divide evenly into --tensors with an even BF16 element count")
    rows = total_bytes // (4 * args.tensors)
    tensors = []
    for index in range(args.tensors):
        mixed = args.layout == "mixed"
        offset_view = mixed and index % 3 == 2
        matrix = torch.full(
            (rows + offset_view, 2), index % 7, device=args.device, dtype=torch.bfloat16
        )
        if mixed and index % 3 == 1:
            matrix = matrix.T
        elif offset_view:
            matrix = matrix[1:]
        tensors.append(matrix)
    if args.device == "cuda":
        torch.cuda.synchronize()
    hashed_bytes = sum(t.detach().cpu().contiguous().untyped_storage().nbytes() for t in tensors)

    def legacy(value):
        return hashlib.sha256(bytes(value.detach().cpu().contiguous().untyped_storage())).hexdigest()

    old, new = [], []
    for index in range(args.warmup + args.repeats):
        order = [(legacy, old), (_tensor_sha256, new)]
        results = []
        for fn, samples in order[::1 if index % 2 == 0 else -1]:
            started = time.perf_counter()
            results.append([fn(tensor) for tensor in tensors])
            if index >= args.warmup:
                samples.append(time.perf_counter() - started)
        if results[0] != results[1]:
            raise RuntimeError("manifest digest differs")

    def summary(samples):
        p50 = statistics.median(samples)
        return {
            "p50_s": p50,
            "p95_s": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
            "gib_per_second_at_p50": hashed_bytes / (1 << 30) / p50,
            "samples_s": samples,
        }

    before, after = summary(old), summary(new)
    report = {
        "device": args.device,
        "hardware": torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
        "torch": str(torch.__version__),
        "payload_bytes": total_bytes,
        "hashed_storage_bytes": hashed_bytes,
        "tensors": args.tensors,
        "layout": args.layout,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "digests_identical": True,
        "before": before,
        "after": after,
        "p50_change_pct": 100 * (after["p50_s"] / before["p50_s"] - 1),
        "p95_change_pct": 100 * (after["p95_s"] / before["p95_s"] - 1),
    }
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
