"""RLix hooks protocol for MILES fullasync rollout (F9, F11).

Import seam: fully_async_rollout.py ONLY calls methods on an RLixHooks instance.
It must NOT import ProgressReport, ray.get_actor, or any rlix types directly.
All RLix wire types are constructed in the RLix-side MilesRLixHooks implementation
(rlix/pipeline/miles_hooks.py). Standalone mode uses NoOpRLixHooks (no-ops throughout).
"""
from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable


@runtime_checkable
class RLixHooks(Protocol):
    """Protocol for RLix progress reporting and lifecycle hooks.

    Implementations:
      - NoOpRLixHooks: no-op, used in standalone mode (DO_TIME_SHARING=False)
      - MilesRLixHooks: real implementation, used in RLix mode (rlix/pipeline/miles_hooks.py)
    """

    def begin_progress_batch(
        self,
        *,
        target_weight_version: int,
        step_target_groups: int,
        initial_completed: int,
        mode: Optional[str] = None,
        adapter_id: Optional[str] = None,
    ) -> None:
        """Open a generation demand window before the wait loop.

        Must be called immediately before the ``while len(data) < target_data_size``
        loop in generate_rollout_async. Sets up the reporter with the target version,
        group target, and batch-open snapshot (initial_completed must NOT be reset to 0
        — caller scans buffer for already-ready groups matching target_weight_version).

        Args:
            target_weight_version: Weight version we are waiting for groups at.
            step_target_groups:    Total groups needed to close the demand window.
            initial_completed:     Groups already ready at loop entry (batch-open snapshot).
            mode:                  Stream mode ("train"/"val"), None for M11.1 single stream.
            adapter_id:            LoRA adapter ID, None for full-finetune.
        """
        ...

    def bump_completed(self, *, target_weight_version: int) -> None:
        """Increment local completed counter when a group is pushed to data.

        Hot path — only increments local state and emits 2% bucket RPCs
        (no ray.get). Safe to call on every group push.

        Args:
            target_weight_version: Version tag carried by this group.
        """
        ...

    def end_progress_batch(self) -> None:
        """Close the demand window (must be called in finally to guarantee cleanup).

        Signals the coordinator that this progress stream is inactive so the
        scheduler no longer sees stale demand.
        """
        ...

    def clear_progress(self) -> None:
        """Alias for end_progress_batch — for coordinator-side clear_progress_stream."""
        ...

    def report_progress(
        self,
        *,
        collected: int,
        bucket: int,
        current_train_step: int,
        new_batch: bool,
        mode: Optional[str] = None,
        adapter_id: Optional[str] = None,
    ) -> None:
        """Send a progress snapshot to the coordinator (fire-and-forget).

        Called internally by bump_completed at 2% bucket transitions.
        """
        ...


class NoOpRLixHooks:
    """No-op RLixHooks implementation for standalone mode (DO_TIME_SHARING=False).

    All methods are silent no-ops. Drop-in replacement so fully_async_rollout.py
    does not need conditional branches for standalone vs RLix mode.
    """

    def begin_progress_batch(
        self,
        *,
        target_weight_version: int,
        step_target_groups: int,
        initial_completed: int,
        mode: Optional[str] = None,
        adapter_id: Optional[str] = None,
    ) -> None:
        pass

    def bump_completed(self, *, target_weight_version: int) -> None:
        pass

    def end_progress_batch(self) -> None:
        pass

    def clear_progress(self) -> None:
        pass

    def report_progress(
        self,
        *,
        collected: int,
        bucket: int,
        current_train_step: int,
        new_batch: bool,
        mode: Optional[str] = None,
        adapter_id: Optional[str] = None,
    ) -> None:
        pass
