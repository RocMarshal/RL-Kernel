# Weight manifest hash benchmark

Local measurements: macOS arm64, PyTorch 2.16.0, `OMP_NUM_THREADS=1`.
The benchmark alternates A/B order and excludes one warmup pair. P95 uses
the nearest rank and equals the maximum for these five measured pairs.

| Workload | CPU p50, old → new | CPU p95, old → new | Raw samples |
|---|---:|---:|---|
| One contiguous BF16 tensor, 4 MiB | 2,117.89 → 1.19 ms | 2,147.16 → 1.25 ms | [JSON](weight-manifest-hash-cpu-single.json) |
| 64 BF16 tensors, 4 MiB; contiguous, transposed and offset views | 2,153.71 → 2.37 ms | 2,161.61 → 2.40 ms | [JSON](weight-manifest-hash-cpu-mixed.json) |

The benchmark checks SHA-256 equality for each tensor in every A/B pair.
It times tensor preparation and hashing, including the device-to-host copy
in CUDA mode. The new path avoids materializing the full Python bytes object
per tensor. CPU peak RSS, CUDA timing, full transport timing and model-level
train/rollout parity remain unmeasured.

From the repository root on an NVIDIA host:

```bash
OMP_NUM_THREADS=1 python -m benchmarks.e2e.benchmark_weight_manifest_hash \
  --device cuda --mib 4 --tensors 64 --layout mixed --repeats 20 \
  --output /tmp/weight-hash-cuda.json
```
