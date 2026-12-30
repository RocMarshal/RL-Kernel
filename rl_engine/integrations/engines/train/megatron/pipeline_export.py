# SPDX-License-Identifier: Apache-2.0
"""Version-preserving native PP state export with exact DP replica checks.

Every actor rank must consume the generator in the same order. Transfer
original-dtype tensors in bounded groups without gathering pickled weights.
"""

import hashlib
import math

import torch
import torch.distributed as dist


def _descriptor(value):
    return dict(
        shape=list(value.shape),
        dtype=str(value.dtype),
        sha256=hashlib.sha256(
            value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        ).hexdigest(),
    )


def _batches(owners, max_tensors, max_bytes):
    batch, pending_bytes = [], 0
    for name, (owner, description) in sorted(owners.items()):
        dtype = getattr(torch, description["dtype"].removeprefix("torch."))
        size = math.prod(description["shape"]) * dtype.itemsize
        if batch and (len(batch) == max_tensors or pending_bytes + size > max_bytes):
            yield batch
            batch, pending_bytes = [], 0
        batch.append((name, owner, description, dtype))
        pending_bytes += size
    if batch:
        yield batch


def export_pipeline_state(
    local_state,
    *,
    pp_group,
    dp_group,
    weight_version=0,
    max_inflight_tensors=1,
    max_inflight_bytes=64 << 20,
):
    """Verify live DP copies, then broadcast each disjoint PP-owned state tensor."""
    if not local_state or not all(isinstance(v, torch.Tensor) for v in local_state.values()):
        raise ValueError("pipeline export requires nonempty actual stage tensors")
    device = next(iter(local_state.values())).device
    local = {name: _descriptor(value) for name, value in local_state.items()}
    limits = (max_inflight_tensors, max_inflight_bytes)
    envelope = dict(weight_version=weight_version, tensors=local, broadcast_limits=limits)
    replicas = [None] * dist.get_world_size(dp_group)
    dist.all_gather_object(replicas, envelope, group=dp_group)
    disagree = any(replica != envelope for replica in replicas)
    failed = torch.tensor(int(disagree), dtype=torch.int32, device=device)
    # Propagate failures across stages before entering any PP broadcast.
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        raise RuntimeError("actual DP replicas differ before pipeline state synchronization")
    stages = [None] * dist.get_world_size(pp_group)
    dist.all_gather_object(stages, envelope, group=pp_group)
    if len({stage["weight_version"] for stage in stages}) != 1:
        raise RuntimeError("pipeline ranks disagree on the actual weight version")
    if any(stage["broadcast_limits"] != limits for stage in stages):
        raise RuntimeError("pipeline ranks disagree on broadcast batch limits")
    if min(limits) < 1:
        raise ValueError("pipeline broadcast batch limits must be positive")
    owners = {}
    for stage_rank, manifest in enumerate(stages):
        for name, description in manifest["tensors"].items():
            if name in owners:
                raise ValueError(f"pipeline state has duplicate ownership: {name}")
            owners[name] = (stage_rank, description)
    ranks = dist.get_process_group_ranks(pp_group)
    stage_rank = dist.get_rank(pp_group)
    for batch in _batches(owners, max_inflight_tensors, max_inflight_bytes):
        asynchronous = len(batch) > 1
        pending = []
        try:
            for name, owner, description, dtype in batch:
                if stage_rank == owner:
                    value = local_state[name].detach().contiguous().clone()
                else:
                    value = torch.empty(description["shape"], dtype=dtype, device=device)
                work = dist.broadcast(
                    value, src=ranks[owner], group=pp_group, async_op=asynchronous
                )
                pending.append((name, description, value, work))
        finally:
            for _, _, _, work in pending:
                if work is not None:
                    work.wait()
        for name, description, value, _ in pending:
            if _descriptor(value) != description:
                raise RuntimeError(f"pipeline state transfer changed original bytes: {name}")
            yield name, value
