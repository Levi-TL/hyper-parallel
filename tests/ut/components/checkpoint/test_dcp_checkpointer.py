# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Unit tests for when the DCP checkpointer publishes its latest-checkpoint pointer."""

import os
import tempfile
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional
from unittest.mock import MagicMock, patch

import torch

from hyper_parallel.components.checkpoint.dcp_checkpointer import (
    LATEST_CHECKPOINT_FILE,
    STEP_PREFIX,
    DistributedCheckpointer,
    _payload_bytes,
    _payload_tensors,
)

_CHECKPOINTER_MODULE = "hyper_parallel.components.checkpoint.dcp_checkpointer"


def _pointer_value(checkpoint_dir: str) -> Optional[int]:
    """Return the step the pointer file names, or None while it does not exist."""
    pointer_path = os.path.join(checkpoint_dir, LATEST_CHECKPOINT_FILE)
    if not os.path.isfile(pointer_path):
        return None
    with open(pointer_path, encoding="utf-8") as handle:
        return int(handle.read().strip())


class TestDistributedCheckpointerPublish(unittest.TestCase):
    """Verify that a checkpoint is published as soon as it is durable."""

    @staticmethod
    def _state() -> Dict[str, Any]:
        """Return a payload shaped like the trainer's, small enough to ignore."""
        return {"model": {"weight": 1}, "extra_state": {"global_step": 7}}

    def test_recovery_aborts_only_the_pending_save(self) -> None:
        """Feature: Recovery cleanup. Description: Drop a pending checkpoint, then
        check and drain again. Expectation: No cancelled Future escapes into training.
        """
        checkpointer = DistributedCheckpointer()
        response = MagicMock()
        checkpointer._async_save_response = response
        checkpointer.abort_async_save()
        response.abort.assert_called_once_with()
        self.assertIsNone(checkpointer._async_save_response)
        checkpointer.raise_for_failed_async_save()
        checkpointer.maybe_wait_for_async_save()
        checkpointer.abort_async_save()
        response.abort.assert_called_once_with()

    def test_async_save_keeps_component_barrier_and_delegates_file_coordination(self) -> None:
        """Feature: Async coordination ownership. Description: Dispatch through the
        component. Expectation: Keep its existing barrier; DCP owns exchange-file coordination.
        """
        checkpointer = DistributedCheckpointer(extra_state_per_rank=False)
        with tempfile.TemporaryDirectory() as save_dir, \
                patch(f"{_CHECKPOINTER_MODULE}._barrier") as barrier, \
                patch(f"{_CHECKPOINTER_MODULE}.dcp_async_save") as save:
            checkpointer.save(save_dir, self._state(), global_step=7, save_async=True)
        save.assert_called_once()
        barrier.assert_called_once_with()

    def test_async_save_publishes_from_its_persist_callback(self) -> None:
        """Publish the pointer when persistence completes, not at the next save.

        Feature: Asynchronous checkpoint publication.
        Description: Dispatch an async save and let its persist callback fire while no
            drain has happened, the way a run continues training after dispatching a save.
        Expectation: The pointer is unwritten while persistence is in flight, the callback
            publishes it on completion, and the later drain leaves it alone.
        """
        captured: Dict[str, Any] = {}

        def _fake_async_save(payload: Dict[str, Any], **kwargs: Any) -> SimpleNamespace:
            """Record the dispatch without persisting anything."""
            del payload
            captured.update(kwargs)
            completion: Future = Future()
            completion.set_result(None)
            return SimpleNamespace(persist_completion=completion)

        checkpointer = DistributedCheckpointer(extra_state_per_rank=False)
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            save_dir = os.path.join(checkpoint_dir, f"{STEP_PREFIX}7")
            with patch(f"{_CHECKPOINTER_MODULE}.dcp_async_save", _fake_async_save):
                checkpointer.save(save_dir, self._state(), global_step=7, save_async=True)

                in_flight = _pointer_value(checkpoint_dir)
                self.assertIsNone(
                    in_flight,
                    f"pointer must not be published before persistence completes, got={in_flight!r}",
                )

                publish: Optional[Callable[[], None]] = captured.get("callback")
                self.assertIsNotNone(
                    publish,
                    f"async save must be handed a persist callback, got kwargs={sorted(captured)}",
                )

                publish()
                published = _pointer_value(checkpoint_dir)
                self.assertEqual(
                    published,
                    7,
                    f"persist callback must publish the checkpoint: expected=7, got={published!r}",
                )

                checkpointer.maybe_wait_for_async_save()
                after_drain = _pointer_value(checkpoint_dir)
                self.assertEqual(
                    after_drain,
                    7,
                    f"draining must leave the published pointer alone: expected=7, got={after_drain!r}",
                )

    def test_a_failed_async_save_is_raised_without_waiting(self) -> None:
        """Re-raise a failed async save on the asking thread, keeping its type.

        Feature: Early reporting of a failed asynchronous save.
        Description: Ask about an async save that is still running, then about one that
            has failed, the way a training loop asks once per step.
        Expectation: The unfinished save is left alone, and the failed one raises the
            exception it failed with rather than a flattened stand-in.
        """
        completion: Future = Future()

        def _fake_async_save(payload: Dict[str, Any], **kwargs: Any) -> SimpleNamespace:
            """Hand back a response whose future the test resolves by hand."""
            del payload, kwargs
            return SimpleNamespace(persist_completion=completion)

        checkpointer = DistributedCheckpointer(extra_state_per_rank=False)
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            save_dir = os.path.join(checkpoint_dir, f"{STEP_PREFIX}7")
            with patch(f"{_CHECKPOINTER_MODULE}.dcp_async_save", _fake_async_save):
                checkpointer.save(save_dir, self._state(), global_step=7, save_async=True)

            # Still running: asking must not block and must not raise.
            checkpointer.raise_for_failed_async_save()

            completion.set_exception(OSError("No space left on device"))
            with self.assertRaises(OSError) as ctx:
                checkpointer.raise_for_failed_async_save()
            self.assertIn(
                "No space left on device",
                str(ctx.exception),
                f"the original failure must reach the caller, got={ctx.exception!r}",
            )
            # Cleared, so the same failure is not reported twice.
            checkpointer.raise_for_failed_async_save()

    def test_a_finished_async_save_is_retired_by_whoever_notices_first(self) -> None:
        """Retire a save that succeeded without raising, leaving the drain nothing to do.

        Feature: Early reporting of a failed asynchronous save.
        Description: Ask about an async save that has completed successfully, the way the
            training loop asks once per step, then drain.
        Expectation: Nothing is raised and the drain turns into a no-op. A finished save
            needs no waiting, so the step that notices it is free to clear it --- what
            must not happen is a step raising on a save that went fine.
        """
        completion: Future = Future()
        completion.set_result(None)

        def _fake_async_save(payload: Dict[str, Any], **kwargs: Any) -> SimpleNamespace:
            """Hand back a response whose persistence already finished."""
            del payload, kwargs
            return SimpleNamespace(persist_completion=completion)

        checkpointer = DistributedCheckpointer(extra_state_per_rank=False)
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            save_dir = os.path.join(checkpoint_dir, f"{STEP_PREFIX}7")
            with patch(f"{_CHECKPOINTER_MODULE}.dcp_async_save", _fake_async_save):
                checkpointer.save(save_dir, self._state(), global_step=7, save_async=True)

            checkpointer.raise_for_failed_async_save()

            with patch(f"{_CHECKPOINTER_MODULE}.logger") as log:
                checkpointer.maybe_wait_for_async_save()
            waited = [call.args[0] for call in log.info.call_args_list if call.args]
            self.assertEqual(
                waited,
                [],
                f"a retired save leaves the drain nothing to wait on, logged={waited}",
            )

    def test_sync_save_publishes_before_returning(self) -> None:
        """Keep the synchronous path publishing inline, under its barriers.

        Feature: Synchronous checkpoint publication.
        Description: Write a checkpoint with ``save_async=false``.
        Expectation: The pointer names the checkpoint by the time ``save`` returns.
        """
        checkpointer = DistributedCheckpointer(extra_state_per_rank=False)
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            save_dir = os.path.join(checkpoint_dir, f"{STEP_PREFIX}3")
            with patch(f"{_CHECKPOINTER_MODULE}.dcp_save") as fake_save:
                checkpointer.save(save_dir, self._state(), global_step=3, save_async=False)

            self.assertEqual(
                fake_save.call_count,
                1,
                f"sync save must reach the storage layer once, got={fake_save.call_count}",
            )
            published = _pointer_value(checkpoint_dir)
            self.assertEqual(
                published,
                3,
                f"sync save must publish before returning: expected=3, got={published!r}",
            )


class TestPayloadByteAccounting(unittest.TestCase):
    """Verify the per-rank payload split reported at save time.

    The split is only a log line, but it runs inside ``save`` before any byte is
    written, so a defect in it aborts the save it was meant to describe. That is
    exactly what an undefined name in the recursion did on a real run: the model
    was fine, the checkpoint never started.
    """

    def test_nested_leaves_are_counted_by_element_size(self) -> None:
        """Feature: Payload accounting. Description: Sum a nested payload.
        Expectation: Every tensor leaf counts numel * element_size, however deep.
        """
        payload = {
            "a": torch.zeros(8, dtype=torch.float32),
            "b": {"c": torch.zeros(4, dtype=torch.bfloat16)},
            "d": [torch.zeros(2, dtype=torch.float16)],
        }
        self.assertEqual(
            _payload_bytes(payload),
            8 * 4 + 4 * 2 + 2 * 2,
            f"nested payload must sum every leaf, got={_payload_bytes(payload)}",
        )

    def test_meta_and_non_tensor_leaves_cost_nothing(self) -> None:
        """Feature: Payload accounting. Description: A meta tensor, a plain value
        and a DTensor-like wrapper. Expectation: Meta costs nothing, a plain value
        costs nothing, and the wrapper counts its local tensor.
        """

        class _LocalWrapper:
            """Stand-in for a DTensor: exposes to_local and nothing else."""

            def __init__(self, tensor: Any) -> None:
                self._tensor = tensor

            def to_local(self) -> Any:
                """Return the tensor this rank would write."""
                return self._tensor

        payload = {
            "meta": torch.zeros(4, device="meta"),
            "scalar": 3,
            "wrapped": _LocalWrapper(torch.zeros(5, dtype=torch.float32)),
        }
        self.assertEqual(
            _payload_bytes(payload),
            5 * 4,
            f"only the local tensor of the wrapper may count, got={_payload_bytes(payload)}",
        )

    def test_save_logs_the_split_and_reaches_the_storage_layer(self) -> None:
        """Feature: Per-rank payload report. Description: Save a tensor payload.
        Expectation: The split is logged once and the save still reaches DCP.
        """
        checkpointer = DistributedCheckpointer(extra_state_per_rank=False)
        state = {
            "model": {"weight": torch.zeros(8, dtype=torch.float32)},
            "optimizer": {"state": {"exp_avg": torch.zeros(4, dtype=torch.bfloat16)}},
        }
        with tempfile.TemporaryDirectory() as save_dir, \
                patch(f"{_CHECKPOINTER_MODULE}.dcp_save") as save, \
                patch(f"{_CHECKPOINTER_MODULE}._barrier"), \
                self.assertLogs(_CHECKPOINTER_MODULE, level="INFO") as logs:
            checkpointer.save(save_dir, state, global_step=1, save_async=False)

        save.assert_called_once()
        split = [line for line in logs.output if "Checkpoint payload on rank" in line]
        self.assertEqual(
            len(split),
            1,
            f"a save must report its payload split exactly once, got={len(split)}",
        )

    def test_tensor_counts_travel_with_the_bytes(self) -> None:
        """Feature: Payload accounting. Description: A payload whose model and
        optimizer halves each hold tensors of different widths.
        Expectation: Bytes and counts are reported per half, so two ranks that
        write the same number of bytes but a different number of tensors can be
        told apart from the log alone.
        """
        payload = {
            "model": {"w0": torch.zeros(8, dtype=torch.bfloat16),
                      "w1": torch.zeros(4, dtype=torch.float32)},
            "optimizer": {"momentum": torch.zeros(8, dtype=torch.float32)},
        }
        self.assertEqual(
            _payload_tensors(payload),
            3,
            f"every tensor leaf counts once, got={_payload_tensors(payload)}",
        )
        # Equal bytes, different counts: one fp32 leaf and two bf16 leaves both cost 16 bytes.
        few = {"a": torch.zeros(4, dtype=torch.float32)}
        many = {"b": torch.zeros(4, dtype=torch.bfloat16), "c": torch.zeros(4, dtype=torch.bfloat16)}
        self.assertEqual(_payload_bytes(few), _payload_bytes(many))
        self.assertNotEqual(_payload_tensors(few), _payload_tensors(many))


if __name__ == "__main__":
    unittest.main()
