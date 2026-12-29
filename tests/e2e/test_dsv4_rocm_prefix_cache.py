# SPDX-License-Identifier: Apache-2.0
"""Full-model ROCm acceptance for DSV4 rollout prefix-cache hits."""

import json
import os
import runpy
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_VERL = _ROOT / "rl_engine" / "integrations" / "orchestrators" / "verl"
_STEPS = 3
_OPT_IN = "RLK_DSV4_PREFIX_CACHE_E2E"


def _read(path):
    return json.loads(path.read_text())


def _score_bits(scores):
    import torch

    return tuple(scores.contiguous().view(torch.int32).tolist())


def _assert_hit_rows_match_actor(run, version, samples):
    """Match cache-hit responses to actual Actor rows, including duplicate responses."""
    import torch

    from rl_engine.integrations.orchestrators.verl.m2f1 import strict_response_parity

    expected = Counter()
    for sample in samples:
        if sample["num_cached_tokens"] <= 0:
            continue
        mask = torch.tensor(sample["response_mask"], dtype=torch.bool)
        scores = torch.tensor(sample["rollout_logprobs"], dtype=torch.float32)
        assert mask.shape == scores.shape and mask.any(), sample["sample_key"]
        tokens = tuple(sample["prompt_ids"] + sample["response_ids"])
        expected[tokens, _score_bits(scores[mask])] += 1
    if not expected:
        return 0

    hit_sequences = {tokens for tokens, _ in expected}
    observed = Counter()
    for path in run.glob(f"update-forward-rank*-v{version + 1}-micro*.pt"):
        batch = torch.load(path, map_location="cpu", weights_only=True)
        assert batch["weight_version"] == version, path
        current, old, rollout = (batch[k] for k in ("current", "old", "rollout_log_probs"))
        mask = batch["response_mask"]
        strict_response_parity(current, rollout, mask)
        strict_response_parity(current, old, mask)
        for tokens, scores, active in zip(batch["input_token_rows"], current, mask, strict=True):
            tokens = tuple(tokens)
            if tokens in hit_sequences:
                observed[tokens, _score_bits(scores[active.bool()])] += 1
    missing_rows = sum((expected - observed).values())
    assert missing_rows == 0, (
        f"policy v{version}: {missing_rows} cache-hit responses lack matching Actor FP32 rows"
    )
    return sum(expected.values())


def test_prefix_cache_hit_evidence_requires_each_hit_and_exact_score_bits(tmp_path):
    import torch

    sample = dict(
        sample_key="prompt-0",
        prompt_ids=[1, 2],
        response_ids=[3],
        response_mask=[1],
        rollout_logprobs=[0.0],
        num_cached_tokens=2,
    )
    path = tmp_path / "update-forward-rank4-v2-micro0.pt"
    scores = torch.tensor([[0.0, 99.0]], dtype=torch.float32)
    torch.save(
        dict(
            weight_version=1,
            input_token_rows=[[1, 2, 3]],
            response_mask=torch.tensor([[1, 0]]),
            current=scores,
            old=scores,
            rollout_log_probs=scores,
        ),
        path,
    )
    assert _assert_hit_rows_match_actor(tmp_path, 1, [sample]) == 1
    with pytest.raises(AssertionError, match="1 cache-hit responses"):
        _assert_hit_rows_match_actor(tmp_path, 1, [sample, dict(sample, sample_key="prompt-1")])
    with pytest.raises(AssertionError, match="1 cache-hit responses"):
        _assert_hit_rows_match_actor(tmp_path, 1, [dict(sample, rollout_logprobs=[-0.0])])


@pytest.mark.e2e
@pytest.mark.skipif(os.getenv(_OPT_IN) != "1", reason=f"set {_OPT_IN}=1 on a ROCm cluster")
def test_dsv4_rocm_prefix_cache_hits_preserve_train_rollout_bits():
    import torch

    profile = os.getenv("PROFILE", "M1F-1")
    topology = _VERL / "verl_config" / "topologies" / f"{profile.lower()}.json"
    if not topology.is_file():
        pytest.fail(f"unknown DSV4 ROCm profile: {profile}", pytrace=False)
    # Read the pins without importing integrations, which registers custom ops.
    pins = runpy.run_path(str(_VERL / "runtime_versions.py"))
    expected = pins["RUNTIMES"][pins["profile_architecture"](_read(topology))]["torch"]
    if not torch.version.hip or torch.__version__ != expected:
        pytest.fail(
            f"{profile} requires pinned ROCm PyTorch {expected}; "
            f"found torch={torch.__version__}, HIP={torch.version.hip!r}",
            pytrace=False,
        )
    required = (
        "CHECKPOINT",
        "TRAIN_DATA",
        "VALIDATION_DATA",
        "NODE_IPS",
        "RAY_ADDRESS",
        "LR",
        "WEIGHT_DECAY",
        "RL_KERNEL_COMMIT",
        "RLK_DSV4_E2E_OUTPUT_ROOT",
    )
    missing = [name for name in required if not os.environ.get(name)]
    assert not missing, f"missing ROCm test settings: {', '.join(missing)}"
    shared = Path(os.environ["RLK_DSV4_E2E_OUTPUT_ROOT"])
    assert shared.is_absolute() and shared.is_dir(), (
        "output root must exist on the shared filesystem"
    )
    root = Path(tempfile.mkdtemp(prefix="dsv4-prefix-cache-", dir=shared))
    baseline, trial = root / "cache-off", root / "cache-on"
    args = [
        sys.executable, "-m", "rl_engine.integrations.orchestrators.verl.plugin_launch",
        "--profile", profile,
        "--checkpoint", os.environ["CHECKPOINT"],
        "--train", os.environ["TRAIN_DATA"],
        "--validation", os.environ["VALIDATION_DATA"],
        "--node-ips", os.environ["NODE_IPS"],
        "--ray-address", os.environ["RAY_ADDRESS"],
        "--learning-rate", os.environ["LR"],
        "--weight-decay", os.environ["WEIGHT_DECAY"],
        "--steps", str(_STEPS),
        "--record-raw-data",
        "--fixed-data-order",
    ]
    print(f"DSV4 ROCm prefix-cache receipts and logs: {root}", flush=True)
    for run, extra in ((baseline, []), (trial, ["--prefix-cache-baseline", str(baseline)])):
        log = root / f"{run.name}.log"
        with log.open("w") as stream:
            result = subprocess.run(
                [*args, "--output", str(run), *extra],
                cwd=_ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        assert result.returncode == 0, f"{run.name} failed (exit {result.returncode}); see {log}"

    off, on = [_read(run / "qualification.json") for run in (baseline, trial)]
    for result in (off, on):
        assert result["status"] == "RECEIPTS_VERIFIED"
        assert result["effective_updates"] == _STEPS
        assert result["mismatch_count"] == 0
    assert "prefix_cache" not in off
    assert on["prefix_cache"]["cached_prompt_tokens"] > 0

    hits_after_update = 0
    for version in range(_STEPS):
        batch = _read(trial / f"v{version}-generate" / "generated-batch.json")
        assert batch["weight_version"] == version
        hits = _assert_hit_rows_match_actor(trial, version, batch["samples"])
        if version > 0:
            hits_after_update += hits
    assert hits_after_update > 0, f"no post-update cache-hit response was compared; see {root}"
