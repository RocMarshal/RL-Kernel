# SPDX-License-Identifier: Apache-2.0
"""A/B the serial and batched PP weight export with torchrun and NVIDIA NCCL."""

import argparse
import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist

from rl_engine.integrations.engines.train.megatron.pipeline_export import export_pipeline_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--tensors-per-stage", type=int, default=256)
    parser.add_argument("--kib-per-tensor", type=int, default=512)
    parser.add_argument("--large-kib", type=int, help="size of every --large-every tensor")
    parser.add_argument("--large-every", type=int, default=8)
    parser.add_argument("--batch-tensors", type=int, default=32)
    parser.add_argument("--batch-mib", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--local-ranks", type=int, help="spawn local ranks using a file rendezvous")
    parser.add_argument("--output", type=Path, help="write the raw samples and summary as JSON")
    args = parser.parse_args()
    if min(args.tensors_per_stage, args.kib_per_tensor, args.repeats) < 1:
        parser.error("tensor counts, sizes and repeats must be positive")
    if args.warmup < 0 or args.batch_tensors < 2 or min(args.batch_mib, args.large_every) < 1:
        parser.error("require nonnegative warmup, batch count >= 2 and positive limits")
    if args.large_kib is not None and args.large_kib <= args.kib_per_tensor:
        parser.error("--large-kib must exceed --kib-per-tensor")
    cuda = args.device == "cuda"
    if cuda and (torch.version.hip or not torch.cuda.is_available()):
        parser.error("requires NVIDIA CUDA")
    if args.local_ranks is not None:
        if args.local_ranks < 2 or (cuda and args.local_ranks > torch.cuda.device_count()):
            parser.error("--local-ranks requires at least two ranks and one visible GPU per rank")
        with tempfile.TemporaryDirectory() as directory:
            url = (Path(directory) / "rendezvous").as_uri()
            torch.multiprocessing.spawn(
                _worker, args=(args, url), nprocs=args.local_ranks, join=True
            )
    else:
        _worker(int(os.environ["LOCAL_RANK"]), args)


def _worker(local_rank, args, url=None):
    cuda = args.device == "cuda"
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    rendezvous = (
        dict(init_method=url, rank=local_rank, world_size=args.local_ranks) if url else {}
    )
    dist.init_process_group("nccl" if cuda else "gloo", **rendezvous)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world < 2:
            raise ValueError("run with at least two ranks")
        for owner in range(world):
            group = dist.new_group([owner])
            if rank == owner:
                dp = group
        sizes = [
            args.large_kib if args.large_kib and i % args.large_every == 0 else args.kib_per_tensor
            for i in range(args.tensors_per_stage)
        ]
        total_bytes = world * sum(sizes) * 1024

        def pattern(owner, index):
            # Exercise the sign bit and noncanonical NaN payloads without float conversion.
            return (-32768, 0, 32705, 0x3F80)[(owner + index) % 4]

        state = {
            f"layer-{rank:04d}.weight-{index:04d}": torch.full(
                (kib * 512,), pattern(rank, index), dtype=torch.int16, device=device
            ).view(torch.bfloat16)
            for index, kib in enumerate(sizes)
        }

        def run(limit, *, verify=False):
            dist.barrier()
            if cuda:
                torch.cuda.synchronize(device)
                base = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            count = 0
            for name, value in export_pipeline_state(
                state,
                pp_group=dist.group.WORLD,
                dp_group=dp,
                max_inflight_tensors=limit,
                max_inflight_bytes=args.batch_mib << 20,
            ):
                count += 1
                if verify:
                    layer, weight = (int(part.rsplit("-", 1)[1]) for part in name.split("."))
                    assert value.dtype == torch.bfloat16 and value.numel() == sizes[weight] * 512
                    if not bool((value.view(torch.int16) == pattern(layer, weight)).all()):
                        raise RuntimeError(f"unexpected BF16 payload bits: {name}")
            if cuda:
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            assert count == world * args.tensors_per_stage
            peak = torch.cuda.max_memory_allocated(device) if cuda else 0
            extra = peak - base if cuda else 0
            stats = torch.tensor([elapsed, peak, extra], device=device, dtype=torch.float64)
            dist.all_reduce(stats, op=dist.ReduceOp.MAX)
            return stats.tolist()

        run(1, verify=True)
        batched = args.batch_tensors
        run(batched, verify=True)
        samples = {1: [], batched: []}
        for index in range(args.warmup + args.repeats):
            for limit in ((1, batched) if index % 2 == 0 else (batched, 1)):
                result = run(limit)
                if index >= args.warmup:
                    samples[limit].append(result)

        def summarize(values):
            seconds, peaks, extras = zip(*values, strict=True)
            p50 = statistics.median(seconds)
            return {
                "p50_s": p50,
                "p95_s": sorted(seconds)[math.ceil(0.95 * len(seconds)) - 1],
                "logical_gib_per_second_at_p50": total_bytes / (1 << 30) / p50,
                "peak_allocated_bytes": int(max(peaks)) if cuda else None,
                "peak_extra_allocated_bytes": int(max(extras)) if cuda else None,
                "samples_s": seconds,
            }

        if rank == 0:
            serial, batch = summarize(samples[1]), summarize(samples[batched])
            report = {
                "device": args.device,
                "backend": str(dist.get_backend()),
                "torch": str(torch.__version__),
                "pp_ranks": world,
                "payload_bytes": total_bytes,
                "tensor_sizes_kib_per_stage": sizes,
                "batch_tensors": batched,
                "batch_mib": args.batch_mib,
                "warmup": args.warmup,
                "repeats": args.repeats,
                "serial": serial,
                "batched": batch,
                "p50_change_pct": 100 * (batch["p50_s"] / serial["p50_s"] - 1),
                "p95_change_pct": 100 * (batch["p95_s"] / serial["p95_s"] - 1),
            }
            rendered = json.dumps(report, indent=2)
            if args.output:
                args.output.write_text(rendered + "\n")
            print(rendered)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
