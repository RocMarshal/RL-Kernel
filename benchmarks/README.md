# Benchmarks

Implementations are grouped by the measured component: `operators`, `layers`,
`backends`, `distributed`, `models`, or `e2e`. Shared profiling code lives in
`common`/`profiling`; tuning experiments belong in `tuning`.

Examples, from the repository root:

```bash
python benchmarks/operators/gemm/benchmark_det_gemm.py --help
python benchmarks/distributed/benchmark_rocm_collectives.py --help
python benchmarks/e2e/benchmark_stateless_executor.py --help
```

Some benchmark entry points require their target accelerator libraries even for
help output. Install the matching CUDA/ROCm environment before using them.
Existing top-level benchmark filenames remain compatibility launchers.

Write new local outputs to `artifacts/benchmarks/`; reviewed measurements belong
in `reports/experiments`, release evidence in `reports/releases`. Historic output
is preserved in `reports/archive`. Keep weights, workload, warmup, repetitions,
clocks, compiler flags, library versions and backend provenance identical for
before/after comparisons. Report both raw samples and median latency; report
throughput and peak memory separately. The refactor has no automatic performance
regression percentage gate.

For PP weight export, run the serial-versus-batched comparison on two NVIDIA
GPUs and run the four-GPU byte and forward parity test:

```bash
python -m benchmarks.e2e.benchmark_pipeline_weight_export --local-ranks 2
python -m pytest -q tests/integrations/common/test_native_pipeline_export.py
```

The benchmark reports the slowest-rank p50/p95, payload bytes, and peak
PyTorch allocation. Serial export remains the default. To try the batched path
in native verl PP export, set `RLK_PP_EXPORT_BATCHED=1` on every Actor worker.
The batch holds at most 32 tensors or 64 MiB, except that a single oversized
tensor is sent on its own. Batching can increase peak memory; compare on the
target topology before enabling it.

The [PP weight export benchmark results](../reports/experiments/pipeline-weight-export-benchmark.md)
include uniform and mixed-size workloads and commands to repeat the comparison
on NVIDIA GPUs.
