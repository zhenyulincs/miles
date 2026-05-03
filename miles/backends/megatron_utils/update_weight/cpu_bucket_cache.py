"""CPU Bucket Cache for RLix partial-overlap weight transfer (F4).

Packs HF-format Megatron weights into fixed-size CPU buckets so that:
- GPU VRAM is fully released after offload (no GPU tensors retained)
- Per-bucket transport to inference engines avoids one-shot model-size GPU staging
- Single cache owner (pp0+dp0+tp0+cp0) stores the cache; other ranks drain collectives

Wire format (cpu_serialize M11.1):
  {"bucket": pinned_cpu_uint8_tensor, "tensors_meta": list[dict]}
  tensors_meta[i] = {"name": str, "shape": list[int], "dtype": str, "offset": int}

Not cuda_ipc (M11.2), not LoRA (M11.5).
"""
from __future__ import annotations

import io
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class BucketRecord:
    """One CPU bucket: packed raw bytes + tensor metadata for unpacking.

    cpu_uint8_bucket is a pinned, contiguous uint8 CPU tensor.
    tensors_meta is the companion metadata needed for reconstruction.
    """

    param_names: List[str]
    shapes: List[List[int]]
    dtypes: List[str]            # e.g. "torch.float32"
    offsets: List[int]           # byte offsets within cpu_uint8_bucket
    used_bytes: int
    cpu_uint8_bucket: torch.Tensor  # 1-D uint8, pinned, contiguous

    @property
    def tensors_meta(self) -> List[Dict]:
        """Serializable metadata list for wire format."""
        return [
            {"name": n, "shape": s, "dtype": d, "offset": o}
            for n, s, d, o in zip(self.param_names, self.shapes, self.dtypes, self.offsets)
        ]


def _pack_tensors_to_buckets(
    hf_named_tensors: List[Tuple[str, torch.Tensor]],
    bucket_size_bytes: int,
) -> List[BucketRecord]:
    """Pack HF-format named tensors into BucketRecord list.

    Packs greedily: each tensor is appended to the current bucket until it
    would exceed bucket_size_bytes, then a new bucket is started.
    Raises RuntimeError if a single tensor exceeds bucket_size_bytes.
    """
    records: List[BucketRecord] = []

    cur_names: List[str] = []
    cur_shapes: List[List[int]] = []
    cur_dtypes: List[str] = []
    cur_offsets: List[int] = []
    cur_parts: List[torch.Tensor] = []
    cur_offset = 0

    def _flush() -> BucketRecord:
        combined = torch.cat(cur_parts, dim=0).pin_memory()
        rec = BucketRecord(
            param_names=list(cur_names),
            shapes=list(cur_shapes),
            dtypes=list(cur_dtypes),
            offsets=list(cur_offsets),
            used_bytes=cur_offset,
            cpu_uint8_bucket=combined,
        )
        return rec

    for name, tensor in hf_named_tensors:
        cpu_tensor = tensor.detach().cpu().contiguous()
        raw = cpu_tensor.view(torch.uint8).flatten()
        nbytes = raw.numel()

        if nbytes > bucket_size_bytes:
            raise RuntimeError(
                f"Parameter {name!r} size {nbytes} bytes exceeds "
                f"bucket_size_bytes {bucket_size_bytes}. "
                f"Increase args.miles_model_update_bucket_size_mb."
            )

        if cur_parts and cur_offset + nbytes > bucket_size_bytes:
            records.append(_flush())
            cur_names.clear(); cur_shapes.clear(); cur_dtypes.clear()
            cur_offsets.clear(); cur_parts.clear()
            cur_offset = 0

        cur_offsets.append(cur_offset)
        cur_names.append(name)
        cur_shapes.append(list(cpu_tensor.shape))
        cur_dtypes.append(str(cpu_tensor.dtype))
        cur_parts.append(raw)
        cur_offset += nbytes

    if cur_parts:
        records.append(_flush())

    return records


class CpuBucketCache:
    """Thread-safe CPU bucket cache for one pipeline's base model weights.

    Single writer (training hook), single slot (overwrites on each step).
    _cache_lock must be held for the entire transport phase to prevent
    a concurrent build from replacing the slot mid-send.

    Version semantics (spec §F4 invariant 2):
      _cache_ready_step is the version tag only — not a slot selector.
      Dual-pointer design is NOT used; ordering invariant (build completes
      before next sync starts) is guaranteed by RLix scheduler request_gpus
      blocking semantics.
    """

    def __init__(self) -> None:
        self._buckets: List[BucketRecord] = []
        self._cache_ready_step: Optional[int] = None
        self._cache_lock = threading.Lock()  # held for full build + full transport

    def build(
        self,
        hf_named_tensors: List[Tuple[str, torch.Tensor]],
        step: int,
        bucket_size_bytes: int,
        check_host_ram: bool = True,
    ) -> None:
        """Build and store bucket records from HF-format named tensors.

        Called by MegatronTrainRayActor.build_cpu_bucket_cache(step) on the
        cache owner rank only. Other ranks participate in collective gather
        but call drain_iterator() instead.

        check_host_ram: if True, verifies 2× model bytes < 80% available RAM.
        """
        import psutil

        # Estimate total model bytes before packing.
        total_model_bytes = sum(
            t.numel() * t.element_size()
            for _, t in hf_named_tensors
        )

        if check_host_ram and total_model_bytes > 0:
            avail = psutil.virtual_memory().available
            required = 2 * total_model_bytes
            assert required < 0.8 * avail, (
                f"Host RAM check failed: 2× model_bytes ({required} bytes) >= "
                f"80% available ({int(0.8 * avail)} bytes). "
                f"available={avail} bytes. Reduce model size or increase host RAM."
            )

        with self._cache_lock:
            new_buckets = _pack_tensors_to_buckets(hf_named_tensors, bucket_size_bytes)
            self._buckets = new_buckets
            self._cache_ready_step = step

    @property
    def cache_ready_step(self) -> Optional[int]:
        return self._cache_ready_step

    def get_bucket_count(self) -> int:
        return len(self._buckets)

    def serialize_bucket_to_bytes(self, bucket_idx: int) -> bytes:
        """Serialize bucket to wire-format bytes (cpu_serialize path).

        Caller holds _cache_lock. Returns serialized dict matching receiver
        schema: {"bucket": cpu_uint8_tensor, "tensors_meta": list[dict]}.
        """
        rec = self._buckets[bucket_idx]
        buf = io.BytesIO()
        torch.save(
            {"bucket": rec.cpu_uint8_bucket, "tensors_meta": rec.tensors_meta},
            buf,
        )
        return buf.getvalue()

    def get_staging_tensor(self, bucket_idx: int) -> torch.Tensor:
        """Return GPU-staged tensor for NCCL broadcast (non-colocate path).

        H2D staging: caller must free after broadcast completes.
        Caller holds _cache_lock.
        """
        rec = self._buckets[bucket_idx]
        return rec.cpu_uint8_bucket.cuda(non_blocking=False)

    def get_bucket_meta(self, bucket_idx: int) -> Dict:
        """Return serializable bucket metadata (for NCCL receiver schema)."""
        rec = self._buckets[bucket_idx]
        return {
            "param_names": rec.param_names,
            "shapes": rec.shapes,
            "dtypes": rec.dtypes,
            "offsets": rec.offsets,
            "used_bytes": rec.used_bytes,
        }


# Module-level singleton — one per Megatron worker process.
_CACHE = CpuBucketCache()


def get_cache() -> CpuBucketCache:
    """Return the module-level CpuBucketCache singleton."""
    return _CACHE
