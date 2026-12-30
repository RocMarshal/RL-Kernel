# Pipeline weight export benchmark

Local measurements: macOS arm64, PyTorch 2.16.0, `OMP_NUM_THREADS=1`.
The benchmark alternates A/B order and excludes one warmup pair. P95 uses
the nearest rank.

| Change and workload | CPU p50, old → new | CPU p95, old → new | Raw samples |
|---|---:|---:|---|
| Two Gloo ranks, each with 128 × 256 KiB, 20 pairs | 107.99 → 99.07 ms (−8.26%) | 108.87 → 100.09 ms (−8.07%) | [JSON](pipeline-weight-export-gloo-uniform.json) |
| Two Gloo ranks, each with 24 × 128 KiB and 8 × 4 MiB, 20 pairs | 99.01 → 98.30 ms (−0.73%) | 101.20 → 100.50 ms (−0.70%) | [JSON](pipeline-weight-export-gloo-mixed.json) |

The PP test compares serial and batched modes of the same exporter. It measures
the slowest rank, including manifest checks, broadcasts, and verification.
Both modes check BF16 payload bits, including signed zero and a NaN payload,
before timed runs. Batching does not reduce logical payload size. The mixed
workload showed little improvement; neither Gloo workload demonstrates a
second-scale gain. CUDA mode also reports peak PyTorch allocated bytes and
the incremental peak above the resident input; these are not device-wide HBM.

From the repository root on an NVIDIA host:

```bash
OMP_NUM_THREADS=1 python -m benchmarks.e2e.benchmark_pipeline_weight_export \
  --device cuda --local-ranks 2 --tensors-per-stage 32 --kib-per-tensor 128 \
  --large-kib 4096 --large-every 4 --repeats 20 --output /tmp/pp-export-nccl.json
```

NVIDIA NCCL timing, peak allocation and model-level train/rollout parity
remain unmeasured.
