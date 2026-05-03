"""MilesPlacementProvider — F12: RLix shared PG adapter for MILES actors.

Maps RLix/ROLL per-worker device allocation (from RollResourceManagerProxy) into
the MILES (PlacementGroup, reordered_bundle_indices, reordered_gpu_ids) triple.

Multi-node-compatible structural invariant (spec §F12 Cut 1'):
  WorkerPlacement uses node-local gpu_ids, NOT global physical GPU IDs.
  This ensures the provider works on multi-node clusters even though the
  M11.1 dev gate runs single-node 4-GPU.

First-build constraint (M11.1): sorted contiguous infer_device_mapping only.
  Non-contiguous mapping needs an explicit scheduler_dp_rank→engine_index adapter
  (follow-up, see spec §F12 and §Cut 1').
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, List, Optional

import ray

logger = logging.getLogger(__name__)


@dataclass
class WorkerPlacement:
    """Per-worker placement metadata — multi-node-compatible.

    placement_group: Ray PlacementGroup allocated by RollResourceManagerProxy
    bundle_index:    Bundle within the placement group for this worker
    node_rank:       Node index (0-based) where this worker runs
    gpu_ids:         Node-local GPU IDs for this worker (NOT global physical IDs)
                     e.g. on a node with CUDA_VISIBLE_DEVICES=4,5,6,7 and 2 GPUs
                     per worker: gpu_ids = [0, 1] (local), NOT [4, 5] (physical)
    """

    placement_group: Any    # ray.util.placement_group.PlacementGroup
    bundle_index: int
    node_rank: int
    gpu_ids: List[int]      # node-local GPU IDs


class MilesPlacementProvider:
    """Converts RLix/ROLL device allocation into MILES placement triples (F12).

    Design:
      - Receives RollResourceManagerProxy (not self-created) from coordinator
      - Receives declared train/infer device_mappings (same source as register_pipeline)
      - Calls proxy.allocate_placement_group(world_size, device_mapping=declared) to
        get per-worker placement groups
      - Converts to per-worker WorkerPlacement with node-local gpu_ids

    M11.1 first-build path: placement_group is created by create_placement_groups(args)
    and injected at construction time (interim until full F12 proxy integration).
    """

    def __init__(
        self,
        *,
        train_device_mapping: List[int],
        infer_device_mapping: List[int],
        gpus_per_train_worker: int = 1,
        gpus_per_infer_engine: int,
        resource_manager_proxy: Optional[Any] = None,   # RollResourceManagerProxy handle
        standalone_pgs: Optional[dict] = None,           # Phase C interim: pre-created PGs
    ) -> None:
        self._train_device_mapping = train_device_mapping
        self._infer_device_mapping = infer_device_mapping
        self._gpus_per_train_worker = gpus_per_train_worker
        self._gpus_per_infer_engine = gpus_per_infer_engine
        self._proxy = resource_manager_proxy
        self._standalone_pgs = standalone_pgs  # Phase C: (pg, bundle_indices, gpu_ids) dicts

    def get_train_workers(self) -> List[WorkerPlacement]:
        """Return per-worker WorkerPlacement for training actors.

        Phase C (interim): uses pre-created placement groups from create_placement_groups.
        Phase E (full): calls RollResourceManagerProxy.allocate_placement_group (sync, not remote).
        """
        if self._standalone_pgs is not None:
            return self._from_standalone_pg("actor")

        if self._proxy is None:
            raise RuntimeError("MilesPlacementProvider: resource_manager_proxy is required in RLix mode")

        # Phase E full path: allocate via proxy (sync method, not Ray remote).
        world_size = len(self._train_device_mapping) // self._gpus_per_train_worker
        allocated: List[List[dict]] = self._proxy.allocate_placement_group(
            world_size, device_mapping=self._train_device_mapping
        )
        return self._allocated_to_worker_placements(allocated)

    def get_rollout_workers(self) -> List[WorkerPlacement]:
        """Return per-engine WorkerPlacement for SGLang inference engines.

        Structural asserts (M11.1 first-build constraints):
          - Engine count matches derived value
          - Each engine's gpu_ids are sorted (contiguous infer_device_mapping)
        """
        if self._standalone_pgs is not None:
            return self._from_standalone_pg("rollout")

        if self._proxy is None:
            raise RuntimeError("MilesPlacementProvider: resource_manager_proxy is required in RLix mode")

        world_size = len(self._infer_device_mapping) // self._gpus_per_infer_engine
        allocated: List[List[dict]] = self._proxy.allocate_placement_group(
            world_size, device_mapping=self._infer_device_mapping
        )
        workers = self._allocated_to_worker_placements(allocated)

        expected_engine_count = len(self._infer_device_mapping) // self._gpus_per_infer_engine
        assert len(workers) == expected_engine_count, (
            f"MilesPlacementProvider: engine count mismatch: "
            f"got {len(workers)}, expected {expected_engine_count}"
        )
        for i, wp in enumerate(workers):
            assert len(wp.gpu_ids) == self._gpus_per_infer_engine, (
                f"Engine {i}: expected {self._gpus_per_infer_engine} gpu_ids, got {len(wp.gpu_ids)}"
            )
            assert wp.gpu_ids == sorted(wp.gpu_ids), (
                f"Engine {i}: gpu_ids must be sorted (first-build contiguous constraint); "
                f"got {wp.gpu_ids}"
            )

        return workers

    def _allocated_to_worker_placements(
        self,
        allocated: List[List[dict]],
    ) -> List[WorkerPlacement]:
        """Convert RollResourceManagerProxy.allocate_placement_group output to WorkerPlacement list.

        Input format: List[List[Dict]] where each inner list is one worker's GPUs.
        Each Dict: {"node_rank": int, "gpu_rank": int, "placement_group": PlacementGroup, ...}
        gpu_rank is node-local (NOT global physical GPU ID) — multi-node-compatible invariant.
        """
        workers = []
        for worker_gpus in allocated:
            if not worker_gpus:
                continue
            # Use first GPU's placement_group and node_rank; all GPUs in a worker share them.
            first = worker_gpus[0]
            pg = first["placement_group"]
            node_rank = int(first["node_rank"])
            # gpu_rank is the node-local GPU index from RollResourceManagerProxy.
            gpu_ids = [int(g["gpu_rank"]) for g in worker_gpus]
            # Bundle index: always 0 — RollResourceManagerProxy creates one PG per node with
            # a single bundle (ray.util.placement_group([bundle]) with a 1-element list).
            bundle_index = 0
            workers.append(WorkerPlacement(
                placement_group=pg,
                bundle_index=bundle_index,
                node_rank=node_rank,
                gpu_ids=gpu_ids,  # node-local IDs per multi-node-compatible invariant
            ))
        return workers

    def _from_standalone_pg(self, role: str) -> List[WorkerPlacement]:
        """Phase C interim: derive WorkerPlacements from pre-created placement groups.

        standalone_pgs[role] = (pg, reordered_bundle_indices, reordered_gpu_ids) from
        create_placement_groups(args). Converts to WorkerPlacement list for compatibility
        with RayTrainGroup/RolloutManager worker_placements interface.
        """
        pg_triple = self._standalone_pgs.get(role)
        if pg_triple is None:
            raise RuntimeError(f"MilesPlacementProvider: no standalone PG for role={role!r}")
        pg, bundle_indices, gpu_ids_flat = pg_triple
        gpus_per_worker = (
            self._gpus_per_train_worker if role == "actor"
            else self._gpus_per_infer_engine
        )
        n_workers = len(bundle_indices) // gpus_per_worker
        workers = []
        for i in range(n_workers):
            start = i * gpus_per_worker
            workers.append(WorkerPlacement(
                placement_group=pg,
                bundle_index=bundle_indices[start],
                node_rank=0,            # M11.1 single-node; multi-node via proxy path
                gpu_ids=list(gpu_ids_flat[start : start + gpus_per_worker]),
            ))
        return workers
