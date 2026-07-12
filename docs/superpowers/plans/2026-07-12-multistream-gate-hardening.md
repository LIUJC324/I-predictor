# Multi-stream Gate Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the existing shared-model multi-stream serving milestone concurrency-safe and prove its behavior with per-stream reproducibility, deterministic fault isolation, and real runtime identity evidence.

**Architecture:** `MultiStreamPredictionService` will use an explicit `OPEN -> CLOSING -> CLOSED` state machine and a condition variable to drain admitted operations before reset. Live statistics remain observational, while `snapshot_quiescent()` blocks new admission, drains active operations, and creates the authoritative report snapshot. The stability runner will inject one accounted frame-order failure, retry it, build deterministic per-stream signatures, and fail closed when any required evidence is absent.

**Tech Stack:** Python 3.11, standard-library `threading`, `concurrent.futures`, `hashlib`, `json`, `unittest`; PyTorch for the existing tiny checkpoint integration test; YAML configuration; repository health-check and acceptance scripts.

## Global Constraints

- Work only on `codex/research-prototype-release`; preserve all pre-existing dirty changes and never reset or checkout them away.
- Use `py -3.11`; the machine's default `python` is Python 3.14 without required NumPy/PyTorch packages.
- Keep `simple_iou` historical defaults and all published checkpoint profiles unchanged.
- Do not create the idsafe-v2 data pack, retrain a checkpoint, implement cross-stream batching, or claim production/safety readiness in M1.
- Keep frozen frames, historical data packs, checkpoint files, configs, and reports immutable; new diagnostics may refresh only their existing ignored output paths during verification.
- Follow red-green-refactor for every behavior change and record the expected failing assertion before implementation.
- One task may stage only the files listed for that task; unrelated existing changes remain untouched until Task 6 audits them.

---

### Task 1: Make shared model loading observable by runtime identity

**Files:**
- Modify: `src/serving/model_runtime.py:1-71`
- Modify: `src/serving/pipeline.py:126-136`
- Modify: `tests/test_multistream_serving.py:75-85,145-220`

**Interfaces:**
- Consumes: `PredictionModelRuntime(checkpoint_path: str | Path, device: str = "auto")` and `MotionPredictionPipeline.runtime_stats() -> dict[str, Any]`.
- Produces: `PredictionModelRuntime.runtime_instance_id: str`; `snapshot()` fields `runtime_instance_id` and truthful `model_load_count`; pipeline runtime stats field `runtime_instance_id`.

- [ ] **Step 1: Extend the fake and write failing runtime identity tests**

Add the ID to `FakeModelRuntime`, then add assertions that one real runtime reports one completed load, two separate runtimes have different IDs, and pipelines expose the ID they actually hold:

```python
class FakeModelRuntime:
    def __init__(self, checkpoint_path: Path, runtime_instance_id: str = "fake-runtime") -> None:
        self.checkpoint_path = checkpoint_path.resolve()
        self.runtime_instance_id = runtime_instance_id

    def snapshot(self) -> dict[str, object]:
        return {
            "checkpoint_path": str(self.checkpoint_path),
            "runtime_instance_id": self.runtime_instance_id,
            "model_load_count": 1,
            "inference_calls": 0,
            "inference_failures": 0,
        }


def runtime_stats(self) -> dict[str, int | str]:
    return {
        "frames_processed": self.frames_processed,
        "processing_failures": self.failures,
        "manual_resets": self.reset_count,
        "runtime_instance_id": self.model_runtime.runtime_instance_id,
    }


def test_runtime_identity_proves_pipelines_share_the_loaded_instance(self) -> None:
    runtime_type = serving_api.PredictionModelRuntime
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "model.pt"
        write_tiny_checkpoint(checkpoint)
        config = PredictionPipelineConfig(
            checkpoint_path=checkpoint,
            device="cpu",
            history_size=2,
        )
        shared = runtime_type(checkpoint_path=checkpoint, device="cpu")
        separate = runtime_type(checkpoint_path=checkpoint, device="cpu")
        first = MotionPredictionPipeline(config, model_runtime=shared)
        second = MotionPredictionPipeline(config, model_runtime=shared)

    shared_snapshot = shared.snapshot()
    self.assertEqual(shared_snapshot["model_load_count"], 1)
    self.assertTrue(shared_snapshot["runtime_instance_id"])
    self.assertNotEqual(
        shared_snapshot["runtime_instance_id"],
        separate.snapshot()["runtime_instance_id"],
    )
    self.assertEqual(
        first.runtime_stats()["runtime_instance_id"],
        shared_snapshot["runtime_instance_id"],
    )
    self.assertEqual(
        second.runtime_stats()["runtime_instance_id"],
        shared_snapshot["runtime_instance_id"],
    )
```

- [ ] **Step 2: Run the target test and verify RED**

Run:

```powershell
py -3.11 -m unittest tests.test_multistream_serving.SharedPredictionRuntimeTest.test_runtime_identity_proves_pipelines_share_the_loaded_instance -v
```

Expected: FAIL because `runtime_instance_id` is absent from the real runtime snapshot and pipeline stats.

- [ ] **Step 3: Implement load completion counting and per-instance identity**

In `model_runtime.py`, initialize the count before loading and set the identity only after the model is completely usable:

```python
import uuid


class PredictionModelRuntime:
    def __init__(self, *, checkpoint_path: str | Path, device: str = "auto") -> None:
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self._model_load_count = 0
        self.torch = __import__("torch")
        self.device, self.device_note = self.resolve_device(self.torch, device)
        checkpoint = self.torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError(
                f"checkpoint must be a mapping with model_state_dict: {self.checkpoint_path}"
            )
        self.checkpoint_config = dict(checkpoint.get("config") or {})
        self.model_cfg = dict(self.checkpoint_config.get("model") or {})
        self.data_cfg = dict(self.checkpoint_config.get("data") or {})
        self.model = build_motion_predictor(self.model_cfg).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.runtime_instance_id = uuid.uuid4().hex
        self._model_load_count += 1
        self._inference_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._inference_calls = 0
        self._inference_failures = 0

    def snapshot(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "checkpoint_path": str(self.checkpoint_path),
                "device": str(self.device),
                "device_note": self.device_note,
                "runtime_instance_id": self.runtime_instance_id,
                "model_load_count": self._model_load_count,
                "inference_calls": self._inference_calls,
                "inference_failures": self._inference_failures,
            }
```

Add to `MotionPredictionPipeline.runtime_stats()`:

```python
"runtime_instance_id": self.model_runtime.runtime_instance_id,
```

- [ ] **Step 4: Run focused and related tests and verify GREEN**

Run:

```powershell
py -3.11 -m unittest tests.test_multistream_serving.SharedPredictionRuntimeTest -v
```

Expected: all shared-runtime tests PASS; each successful runtime reports exactly one load and a non-empty unique instance ID.

- [ ] **Step 5: Commit Task 1**

```powershell
git add src/serving/model_runtime.py src/serving/pipeline.py tests/test_multistream_serving.py
git diff --cached --check
git commit -m "feat: 增强共享模型运行时可观测性"
```

### Task 2: Drain admitted updates before closing and reset every removed slot

**Files:**
- Modify: `src/serving/multistream.py:49-273`
- Modify: `tests/test_multistream_serving.py:88-142,222-430`

**Interfaces:**
- Consumes: per-stream `_StreamSlot.lock`, `pipeline.update()`, `pipeline.reset()`.
- Produces: service states `open`, `closing`, `closed`; `close()` drain semantics; `service_state`, `active_operations`, and `close_wait_count` statistics; reset-on-remove/evict/failure behavior.

- [ ] **Step 1: Make the fake pipeline event-driven and write close/cleanup tests**

Extend `FakePipeline` with optional events and preserve its existing behavior:

```python
def __init__(
    self,
    config: PredictionPipelineConfig,
    *,
    model_runtime: FakeModelRuntime,
    probe: PipelineConcurrencyProbe,
    fail_stream: str = "",
    update_started: threading.Event | None = None,
    release_update: threading.Event | None = None,
) -> None:
    self.config = config
    self.model_runtime = model_runtime
    self.probe = probe
    self.fail_stream = fail_stream
    self.update_started = update_started
    self.release_update = release_update
    self.stream_id = str(config.metadata["stream_id"])
    self.frames_processed = 0
    self.failures = 0
    self.reset_count = 0

def update(self, frame: FrameDetections) -> list[str]:
    self.probe.enter()
    try:
        if self.update_started is not None:
            self.update_started.set()
        if self.release_update is not None:
            if not self.release_update.wait(timeout=2.0):
                raise TimeoutError("test update was not released")
        if self.stream_id == self.fail_stream:
            self.failures += 1
            raise RuntimeError(f"stream {self.stream_id} failed")
        self.frames_processed += 1
        return [frame.session_id]
    finally:
        self.probe.leave()
```

Add a deterministic blocking fake and extend `_build_fake_service()` with optional `pipeline_registry`, `pipeline_type`, and `pipeline_kwargs` parameters while keeping its existing `(service, probe)` return shape:

```python
def _build_fake_service(
    self,
    root: Path,
    *,
    max_streams: int = 4,
    idle_timeout_seconds: float = 0.0,
    clock=lambda: 0.0,
    fail_stream: str = "",
    pipeline_registry: dict[str, FakePipeline] | None = None,
    pipeline_type=FakePipeline,
    pipeline_kwargs: dict[str, object] | None = None,
    update_started: threading.Event | None = None,
    release_update: threading.Event | None = None,
):
    service_type = serving_api.MultiStreamPredictionService
    config_type = serving_api.MultiStreamServiceConfig
    checkpoint = root / "fake.pt"
    probe = PipelineConcurrencyProbe()
    runtime = FakeModelRuntime(checkpoint)
    extra = dict(pipeline_kwargs or {})

    def factory(config, *, model_runtime):
        pipeline = pipeline_type(
            config,
            model_runtime=model_runtime,
            probe=probe,
            fail_stream=fail_stream,
            update_started=update_started,
            release_update=release_update,
            **extra,
        )
        if pipeline_registry is not None:
            pipeline_registry[pipeline.stream_id] = pipeline
        return pipeline

    service = service_type(
        config_type(
            pipeline_config=PredictionPipelineConfig(
                checkpoint_path=checkpoint,
                device="cpu",
            ),
            max_streams=max_streams,
            idle_timeout_seconds=idle_timeout_seconds,
        ),
        model_runtime=runtime,
        pipeline_factory=factory,
        clock=clock,
    )
    return service, probe


class BlockingFakePipeline(FakePipeline):
    def __init__(
        self,
        *args,
        entered_events: list[threading.Event],
        release_events: list[threading.Event],
        event_log: list[str],
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.entered_events = entered_events
        self.release_events = release_events
        self.event_log = event_log
        self.update_calls = 0

    def update(self, frame: FrameDetections) -> list[str]:
        call_index = self.update_calls
        self.update_calls += 1
        self.event_log.append(f"update_{call_index}_enter")
        self.entered_events[call_index].set()
        if not self.release_events[call_index].wait(timeout=2.0):
            raise TimeoutError(f"update {call_index} was not released")
        self.frames_processed += 1
        self.event_log.append(f"update_{call_index}_exit")
        return [frame.session_id]

    def reset(self) -> None:
        self.event_log.append("reset")
        super().reset()


def test_close_waits_for_two_admitted_same_stream_updates_and_no_update_runs_after_return(self) -> None:
    entered = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]
    event_log: list[str] = []
    pipelines: dict[str, FakePipeline] = {}
    with tempfile.TemporaryDirectory() as tmp:
        service, _ = self._build_fake_service(
            Path(tmp),
            pipeline_registry=pipelines,
            pipeline_type=BlockingFakePipeline,
            pipeline_kwargs={
                "entered_events": entered,
                "release_events": release,
                "event_log": event_log,
            },
        )
        with ThreadPoolExecutor(max_workers=3) as executor:
            first = executor.submit(service.update, "camera_a", make_frame("camera_a", 0))
            self.assertTrue(entered[0].wait(timeout=1.0))
            second = executor.submit(service.update, "camera_a", make_frame("camera_a", 1))
            with service._condition:
                self.assertTrue(
                    service._condition.wait_for(
                        lambda: service._active_operations == 2,
                        timeout=1.0,
                    )
                )
            closer = executor.submit(service.close)
            with service._condition:
                self.assertTrue(
                    service._condition.wait_for(
                        lambda: service._state == "closing",
                        timeout=1.0,
                    )
                )
            release[0].set()
            self.assertTrue(entered[1].wait(timeout=1.0))
            self.assertFalse(closer.done(), "close returned while the queued update was active")
            release[1].set()
            first.result(timeout=1.0)
            second.result(timeout=1.0)
            closer.result(timeout=1.0)

        self.assertEqual(pipelines["camera_a"].frames_processed, 2)
        self.assertEqual(pipelines["camera_a"].reset_count, 1)
        self.assertLess(event_log.index("update_0_exit"), event_log.index("reset"))
        self.assertLess(event_log.index("update_1_exit"), event_log.index("reset"))
        self.assertEqual(service.runtime_stats()["service_state"], "closed")
        calls_after_close = pipelines["camera_a"].update_calls
        with self.assertRaises(serving_api.MultiStreamServiceClosedError):
            service.update("camera_a", make_frame("camera_a", 2))
        self.assertEqual(pipelines["camera_a"].update_calls, calls_after_close)

def test_closing_rejects_new_updates_and_concurrent_close_resets_once(self) -> None:
    entered = [threading.Event()]
    release = [threading.Event()]
    event_log: list[str] = []
    pipelines: dict[str, FakePipeline] = {}
    with tempfile.TemporaryDirectory() as tmp:
        service, _ = self._build_fake_service(
            Path(tmp),
            pipeline_registry=pipelines,
            pipeline_type=BlockingFakePipeline,
            pipeline_kwargs={
                "entered_events": entered,
                "release_events": release,
                "event_log": event_log,
            },
        )
        with ThreadPoolExecutor(max_workers=3) as executor:
            update = executor.submit(service.update, "camera_a", make_frame("camera_a"))
            self.assertTrue(entered[0].wait(timeout=1.0))
            close_a = executor.submit(service.close)
            with service._condition:
                self.assertTrue(
                    service._condition.wait_for(
                        lambda: service._state == "closing",
                        timeout=1.0,
                    )
                )
            close_b = executor.submit(service.close)
            with self.assertRaises(serving_api.MultiStreamServiceClosedError):
                service.update("camera_b", make_frame("camera_b"))
            self.assertFalse(close_a.done())
            self.assertFalse(close_b.done())
            release[0].set()
            update.result(timeout=1.0)
            close_a.result(timeout=1.0)
            close_b.result(timeout=1.0)

    self.assertEqual(pipelines["camera_a"].reset_count, 1)
    self.assertEqual(service.runtime_stats()["service_state"], "closed")

def test_failed_first_frame_resets_pipeline_and_releases_capacity(self) -> None:
    pipelines: dict[str, FakePipeline] = {}
    with tempfile.TemporaryDirectory() as tmp:
        service, _ = self._build_fake_service(
            Path(tmp),
            max_streams=1,
            fail_stream="bad",
            pipeline_registry=pipelines,
        )
        with self.assertRaisesRegex(RuntimeError, "bad"):
            service.update("bad", make_frame("bad"))
        self.assertEqual(pipelines["bad"].reset_count, 1)
        service.update("good", make_frame("good"))
        self.assertEqual(service.runtime_stats()["stream_ids"], ["good"])

def test_idle_eviction_and_remove_reset_the_pipeline_once(self) -> None:
    clock_value = [0.0]
    pipelines: dict[str, FakePipeline] = {}
    with tempfile.TemporaryDirectory() as tmp:
        service, _ = self._build_fake_service(
            Path(tmp),
            idle_timeout_seconds=5.0,
            clock=lambda: clock_value[0],
            pipeline_registry=pipelines,
        )
        service.update("idle", make_frame("idle"))
        idle_pipeline = pipelines["idle"]
        clock_value[0] = 6.0
        self.assertEqual(service.evict_idle(), ["idle"])
        self.assertEqual(idle_pipeline.reset_count, 1)
        service.update("removed", make_frame("removed"))
        removed_pipeline = pipelines["removed"]
        self.assertTrue(service.remove_stream("removed"))
        self.assertEqual(removed_pipeline.reset_count, 1)
```

- [ ] **Step 2: Run the new tests and verify RED**

Run:

```powershell
py -3.11 -m unittest tests.test_multistream_serving.MultiStreamPredictionServiceTest -v
```

Expected: FAIL because the current service has no condition/state/admitted-operation contract, clears slots before admitted updates drain, and idle eviction does not reset its pipeline.

- [ ] **Step 3: Add the condition-backed state machine and operation accounting**

Add state fields in `__init__`:

```python
self._condition = threading.Condition(self._lock)
self._state = "open"
self._active_operations = 0
self._close_wait_count = 0
self._quiescing = False
```

Use these helpers for `update()` and `reset_stream()` admission/completion:

```python
def _begin_operation_locked(self) -> None:
    if self._state != "open":
        raise MultiStreamServiceClosedError(
            f"multi-stream service is {self._state}"
        )
    self._active_operations += 1

def _finish_operation_locked(self) -> None:
    self._active_operations -= 1
    if self._active_operations < 0:
        raise RuntimeError("active operation count became negative")
    self._condition.notify_all()

@staticmethod
def _reset_slot(slot: _StreamSlot) -> None:
    with slot.lock:
        slot.pipeline.reset()
```

In every successful and failing `update()` completion block, call `_finish_operation_locked()` after decrementing `slot.in_flight`. If pipeline construction fails after admission, finish the operation in the constructor exception path. `reset_stream()`, `remove_stream()`, and explicit `evict_idle()` must also begin and finish one operation in `try/finally`; capacity-triggered eviction is already owned by the admitting update operation.

Replace `close()` with drain semantics:

```python
def close(self) -> None:
    with self._condition:
        if self._state == "closed":
            return
        if self._state == "closing":
            self._close_wait_count += 1
            self._condition.wait_for(lambda: self._state == "closed")
            return
        self._state = "closing"
        self._condition.wait_for(lambda: not self._quiescing)
        if self._active_operations > 0:
            self._close_wait_count += 1
        self._condition.wait_for(lambda: self._active_operations == 0)
        slots = list(self._slots.values())

    reset_errors: list[Exception] = []
    try:
        for slot in slots:
            try:
                self._reset_slot(slot)
            except Exception as exc:
                reset_errors.append(exc)
    finally:
        with self._condition:
            self._streams_removed += len(self._slots)
            self._slots.clear()
            self._state = "closed"
            self._condition.notify_all()
    if reset_errors:
        raise RuntimeError(
            f"{len(reset_errors)} pipeline reset(s) failed during close"
        ) from reset_errors[0]
```

Make `remove_stream()` and idle eviction claim teardown ownership by popping only slots with `in_flight == 0` while holding the service lock, then call `_reset_slot()` exactly once. A second remove/evict therefore sees no slot and cannot reset it again. All public mutators must reject state other than `open`.

On the first-frame failure path, pop the slot under the service lock only after its `in_flight` count reaches zero, save that slot in a local `retired_slot`, finish the service operation and release the service lock, then call `_reset_slot(retired_slot)` before re-raising the original pipeline exception. This releases capacity and guarantees cleanup without holding the service lock during reset.

Expose these fields from the service-owned portion of `runtime_stats()`:

```python
"closed": self._state == "closed",
"service_state": self._state,
"active_operations": self._active_operations,
"close_wait_count": self._close_wait_count,
```

- [ ] **Step 4: Run the complete multi-stream service test class and verify GREEN**

Run:

```powershell
py -3.11 -m unittest tests.test_multistream_serving.MultiStreamPredictionServiceTest -v
```

Expected: all service tests PASS; close does not return until both admitted same-stream calls finish; every detached pipeline resets once.

- [ ] **Step 5: Commit Task 2**

```powershell
git add src/serving/multistream.py tests/test_multistream_serving.py
git diff --cached --check
git commit -m "fix: 排空多流更新后再关闭服务"
```

### Task 3: Add explicit live and quiescent statistics snapshots

**Files:**
- Modify: `src/serving/multistream.py:210-248`
- Modify: `tests/test_multistream_serving.py:222-430`

**Interfaces:**
- Consumes: Task 2 condition variable and active-operation counter.
- Produces: `runtime_stats()` with `snapshot_mode="live"`; `snapshot_quiescent() -> dict[str, Any]` with `snapshot_mode="quiescent"`, zero active operations, timestamps, per-stream runtime IDs, and a single shared runtime ID.

- [ ] **Step 1: Write failing snapshot mode and drain tests**

```python
def test_live_stats_are_labeled_and_expose_per_stream_runtime_identity(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        service, _, _ = self._build_fake_service(Path(tmp))
        service.update("camera_a", make_frame("camera_a"))
        stats = service.runtime_stats()

    self.assertEqual(stats["snapshot_mode"], "live")
    self.assertLessEqual(stats["snapshot_started_at"], stats["snapshot_finished_at"])
    self.assertEqual(stats["runtime_instance_ids"], ["fake-runtime"])
    self.assertEqual(
        stats["per_stream"]["camera_a"]["runtime_instance_id"],
        "fake-runtime",
    )

def test_quiescent_snapshot_waits_for_admitted_update_and_reports_zero_active(self) -> None:
    started = threading.Event()
    release = threading.Event()
    with tempfile.TemporaryDirectory() as tmp:
        service, _, _ = self._build_fake_service(
            Path(tmp),
            update_started=started,
            release_update=release,
        )
        with ThreadPoolExecutor(max_workers=2) as executor:
            update = executor.submit(service.update, "camera_a", make_frame("camera_a"))
            self.assertTrue(started.wait(timeout=1.0))
            snapshot = executor.submit(service.snapshot_quiescent)
            with service._condition:
                self.assertTrue(
                    service._condition.wait_for(
                        lambda: service._quiescing,
                        timeout=1.0,
                    )
                )
            self.assertFalse(snapshot.done())
            release.set()
            update.result(timeout=1.0)
            stats = snapshot.result(timeout=1.0)

    self.assertEqual(stats["snapshot_mode"], "quiescent")
    self.assertEqual(stats["active_operations"], 0)
    self.assertEqual(stats["per_stream"]["camera_a"]["service_successful_updates"], 1)
```

- [ ] **Step 2: Run snapshot tests and verify RED**

Run:

```powershell
py -3.11 -m unittest tests.test_multistream_serving.MultiStreamPredictionServiceTest.test_live_stats_are_labeled_and_expose_per_stream_runtime_identity tests.test_multistream_serving.MultiStreamPredictionServiceTest.test_quiescent_snapshot_waits_for_admitted_update_and_reports_zero_active -v
```

Expected: FAIL because snapshot mode/timestamps/runtime IDs and `snapshot_quiescent()` do not exist.

- [ ] **Step 3: Implement observational live snapshots and a quiescent barrier**

Use the `_quiescing` boolean initialized in Task 2. Before beginning a public operation, wait while quiescing and state is open:

```python
while self._quiescing and self._state == "open":
    self._condition.wait()
self._begin_operation_locked()
```

Factor snapshot collection into a helper that never holds the service lock while taking a slot lock:

```python
def _collect_snapshot(
    self,
    *,
    mode: str,
    started_at: float,
) -> dict[str, Any]:
    with self._lock:
        slots = list(self._slots.items())
        base = self._service_snapshot_locked(slots)
    per_stream: dict[str, Any] = {}
    for stream_id, slot in slots:
        with slot.lock:
            pipeline_stats = dict(slot.pipeline.runtime_stats())
            per_stream[stream_id] = {
                **pipeline_stats,
                "created_at": slot.created_at,
                "last_activity": slot.last_activity,
                "in_flight": slot.in_flight,
                "service_updates_received": slot.updates_received,
                "service_successful_updates": slot.successful_updates,
                "service_failed_updates": slot.failed_updates,
                "service_predictions_emitted": slot.predictions_emitted,
            }
    runtime_snapshot = self.model_runtime.snapshot()
    runtime_ids = sorted(
        {
            str(item.get("runtime_instance_id"))
            for item in per_stream.values()
            if item.get("runtime_instance_id")
        }
    )
    return {
        **base,
        "snapshot_mode": mode,
        "snapshot_started_at": started_at,
        "snapshot_finished_at": float(self._clock()),
        "runtime_instance_ids": runtime_ids,
        "model_runtime": runtime_snapshot,
        "per_stream": per_stream,
    }
```

Implement the public methods:

```python
def runtime_stats(self) -> dict[str, Any]:
    return self._collect_snapshot(
        mode="live",
        started_at=float(self._clock()),
    )

def snapshot_quiescent(self) -> dict[str, Any]:
    started_at = float(self._clock())
    with self._condition:
        self._condition.wait_for(
            lambda: not self._quiescing or self._state != "open"
        )
        self._ensure_open()
        self._quiescing = True
        self._condition.wait_for(lambda: self._active_operations == 0)
    try:
        return self._collect_snapshot(mode="quiescent", started_at=started_at)
    finally:
        with self._condition:
            self._quiescing = False
            self._condition.notify_all()
```

The service-owned base snapshot must be copied under `_lock`; quiescent mode guarantees no operation mutates the captured slots. Do not acquire service lock while waiting for a slot lock.

- [ ] **Step 4: Run all multi-stream service tests and verify GREEN**

Run:

```powershell
py -3.11 -m unittest tests.test_multistream_serving -v
```

Expected: all tests PASS without timeouts or deadlocks.

- [ ] **Step 5: Commit Task 3**

```powershell
git add src/serving/multistream.py tests/test_multistream_serving.py
git diff --cached --check
git commit -m "feat: 增加多流静默快照屏障"
```

### Task 4: Generate deterministic per-stream signatures and inject one recoverable fault

**Files:**
- Modify: `scripts/run_multistream_stability_test.py:1-514`
- Modify: `tests/test_multistream_stability.py:20-126`
- Modify: `configs/multistream_stability_public_v2_bytetrack.yaml:1-43`

**Interfaces:**
- Consumes: `snapshot_quiescent()`, `TrajectoryPrediction`, `FrameOrderError`, configured streams and cycles.
- Produces: `build_stream_cycle_signature(...)`; metrics `per_stream_cycle_signatures`, `fault_injections`, `isolated_faults`, `fault_recoveries`, `fault_events`, `unexpected_errors`, `runtime_instance_ids`, and `per_stream_runtime_instance_ids`.

- [ ] **Step 1: Expand passing fixtures and write failing evaluator/signature tests**

Update `passing_metrics()` with fail-closed evidence:

```python
"failed_updates": 1,
"fault_injections": 1,
"isolated_faults": 1,
"fault_recoveries": 1,
"unexpected_errors": 0,
"fault_events": [
    {
        "stream_id": "a",
        "observed_exception": "FrameOrderError",
        "error_code": "frame_order",
        "history_established": True,
        "target_retry_succeeded": True,
        "peer_streams_succeeded": True,
        "peer_reset_counts_unchanged": True,
        "isolated": True,
    }
],
"runtime_instance_ids": ["runtime-1"],
"per_stream_runtime_instance_ids": {
    "a": "runtime-1",
    "b": "runtime-1",
    "c": "runtime-1",
},
"snapshot_mode": "quiescent",
"snapshot_started_at": 10.0,
"snapshot_finished_at": 11.0,
"per_stream_cycle_signatures": [
    {
        "cycle": 0,
        "streams": {
            stream_id: {"sha256": f"sig-{stream_id}", "summary": {"track_ids": [1]}}
            for stream_id in ("a", "b", "c")
        },
    },
    {
        "cycle": 1,
        "streams": {
            stream_id: {"sha256": f"sig-{stream_id}", "summary": {"track_ids": [1]}}
            for stream_id in ("a", "b", "c")
        },
    },
],
```

Add gates:

```python
"require_per_stream_reproducibility": True,
"require_fault_isolation": True,
"min_isolated_faults": 1,
"require_shared_runtime_identity": True,
"require_quiescent_snapshot": True,
```

Add focused tests:

```python
def test_rejects_missing_or_mismatched_per_stream_signatures(self) -> None:
    module = load_multistream_stability_module()
    metrics = passing_metrics()
    metrics["per_stream_cycle_signatures"][1]["streams"]["b"]["sha256"] = "changed"
    result = module.evaluate_multistream_stability(metrics, gates())
    self.assertEqual(result["status"], "fail")
    self.assertTrue(any("per_stream_reproducibility" in item for item in result["failures"]))

def test_accepts_accounted_fault_but_rejects_unexpected_failure(self) -> None:
    module = load_multistream_stability_module()
    self.assertEqual(
        module.evaluate_multistream_stability(passing_metrics(), gates())["status"],
        "pass",
    )
    metrics = passing_metrics()
    metrics["failed_updates"] = 2
    metrics["unexpected_errors"] = 1
    result = module.evaluate_multistream_stability(metrics, gates())
    self.assertEqual(result["status"], "fail")
    self.assertTrue(any("unexpected" in item for item in result["failures"]))

def test_stream_signature_is_order_independent_but_trajectory_sensitive(self) -> None:
    module = load_multistream_stability_module()
    rows = [
        {"frame_number": 1, "track_id": 2, "status": "ok", "future": [[2.0, 3.0]]},
        {"frame_number": 1, "track_id": 1, "status": "ok", "future": [[1.0, 2.0]]},
    ]
    first = module.build_stream_cycle_signature(rows=list(rows), lifecycle={"session_resets": 0})
    second = module.build_stream_cycle_signature(rows=list(reversed(rows)), lifecycle={"session_resets": 0})
    changed_rows = [dict(item) for item in rows]
    changed_rows[0] = {**changed_rows[0], "future": [[9.0, 9.0]]}
    changed = module.build_stream_cycle_signature(rows=changed_rows, lifecycle={"session_resets": 0})
    self.assertEqual(first["sha256"], second["sha256"])
    self.assertNotEqual(first["sha256"], changed["sha256"])
```

- [ ] **Step 2: Run evaluator tests and verify RED**

Run:

```powershell
py -3.11 -m unittest tests.test_multistream_stability -v
```

Expected: FAIL because the signature builder and new fail-closed evidence checks do not exist.

- [ ] **Step 3: Implement stable signature helpers**

Add `hashlib` and helpers to the runner:

```python
def _quantized_points(points: Any, digits: int = 4) -> list[list[float]]:
    return [
        [round(float(value), digits) for value in point[:2]]
        for point in list(points or [])
    ]

def build_stream_cycle_signature(
    *,
    rows: list[dict[str, Any]],
    lifecycle: dict[str, Any],
) -> dict[str, Any]:
    normalized_rows = sorted(
        rows,
        key=lambda item: (
            int(item["frame_number"]),
            int(item["track_id"]),
            str(item["status"]),
        ),
    )
    status_counts = Counter(str(item["status"]) for item in normalized_rows)
    track_ids = sorted({int(item["track_id"]) for item in normalized_rows})
    last_row = normalized_rows[-1] if normalized_rows else {}
    payload = {
        "rows": normalized_rows,
        "track_ids": track_ids,
        "prediction_status_counts": dict(sorted(status_counts.items())),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "summary": {
            "track_ids": track_ids,
            "prediction_status_counts": payload["prediction_status_counts"],
            "prediction_rows": len(normalized_rows),
            "final_session_id": str(lifecycle.get("normalized_session_id", "")),
            "reset_counts": {
                "session_resets": int(lifecycle.get("session_resets", 0)),
                "order_resets": int(lifecycle.get("order_resets", 0)),
                "manual_resets": int(lifecycle.get("manual_resets", 0)),
            },
            "frames_rejected": int(lifecycle.get("frames_rejected", 0)),
            "last_history_point": list(last_row.get("history_last") or []),
            "future_points_summary": list(last_row.get("future") or []),
        },
    }
```

Rows built from predictions must contain `frame_number`, `track_id`, `status`, quantized final history point, and quantized full future points. Do not hash completion order, clocks, generated cycle session suffixes, runtime IDs, or raw cumulative reset counters.

- [ ] **Step 4: Add deterministic fault injection and fail-closed evaluation**

Import `FrameOrderError`. Read this configuration:

```yaml
fault_injection:
  enabled: true
  mode: frame_order
  stream_id: dark_tunnel
  cycle: 0
  frame_number: 15
  expected_exception: FrameOrderError
```

At the configured round, call `snapshot_quiescent()` before submitting work and save each peer's `session_resets`, `order_resets`, and `manual_resets`. Submit the previous accepted target frame with the current cycle session ID. Require `FrameOrderError.code == "frame_order"`, require every peer future to succeed, then submit the correct target frame and record its predictions exactly as a normal frame. Call `snapshot_quiescent()` again and derive `peer_reset_counts_unchanged` by comparing the saved peer counters; do not trust a self-reported boolean. Create an event with:

```python
event = {
    "cycle": cycle,
    "frame_number": frame_number,
    "stream_id": target_stream_id,
    "mode": "frame_order",
    "expected_exception": "FrameOrderError",
    "observed_exception": type(exc).__name__,
    "error_code": getattr(exc, "code", ""),
    "history_established": frame_number > 0,
    "target_retry_succeeded": retry_succeeded,
    "peer_streams_succeeded": not peer_errors,
    "peer_reset_counts_unchanged": peer_reset_counts_unchanged,
}
event["isolated"] = all(
    (
        event["observed_exception"] == event["expected_exception"],
        event["error_code"] == "frame_order",
        event["history_established"],
        event["target_retry_succeeded"],
        event["peer_streams_succeeded"],
        event["peer_reset_counts_unchanged"],
    )
)
```

Use `service.snapshot_quiescent()` after each cycle and for the final report. Keep legacy `cycle_signatures`, add per-stream signatures, runtime identity maps, fault metrics, and `unexpected_errors`. Update `evaluate_multistream_stability()` so:

Replace the existing unconditional `failed_updates != 0` failure with the accounted-fault equality below; leaving both checks in place would make the intentional fault impossible to pass.

```python
failed_updates == fault_injections == isolated_faults
fault_recoveries == fault_injections
unexpected_errors == 0
len(runtime_instance_ids) == 1
all(
    value == runtime_instance_ids[0]
    for value in per_stream_runtime_instance_ids.values()
)
snapshot_mode == "quiescent"
```

and every expected stream has a non-empty readable signature whose SHA-256 is identical across cycles. Missing evidence is failure, even when the legacy fields look healthy.

- [ ] **Step 5: Update the formal gate config**

Add:

```yaml
gates:
  require_per_stream_reproducibility: true
  require_fault_isolation: true
  min_isolated_faults: 1
  require_shared_runtime_identity: true
  require_quiescent_snapshot: true
```

Keep all existing throughput/resource thresholds unchanged.

- [ ] **Step 6: Run the evaluator and service integration tests and verify GREEN**

Run:

```powershell
py -3.11 -m unittest tests.test_multistream_serving tests.test_multistream_stability -v
```

Expected: all tests PASS; the passing fixture includes one fully accounted injected failure and identical per-stream signatures.

- [ ] **Step 7: Commit Task 4**

```powershell
git add scripts/run_multistream_stability_test.py tests/test_multistream_stability.py configs/multistream_stability_public_v2_bytetrack.yaml
git diff --cached --check
git commit -m "test: 强化多流故障隔离与逐流签名门禁"
```

### Task 5: Make acceptance fail closed on the new evidence

**Files:**
- Modify: `scripts/generate_acceptance_report.py:441-511`
- Modify: `tests/test_acceptance_report.py:80-133,682-723`
- Modify: `docs/TESTING.md:1-60`
- Modify: `docs/STATUS.md:67-75,98-110`

**Interfaces:**
- Consumes: the Task 4 multistream report schema.
- Produces: acceptance status that independently verifies per-stream signatures, accounted fault isolation, one real shared runtime identity, and a quiescent snapshot.

- [ ] **Step 1: Write failing acceptance tests for each missing evidence class**

Create a helper that writes a complete passing report fixture, then mutate one class of evidence at a time:

```python
def complete_multistream_payload() -> dict[str, object]:
    stream_ids = ("a", "b", "c")
    signatures = [
        {
            "cycle": cycle,
            "streams": {
                stream_id: {
                    "sha256": f"sig-{stream_id}",
                    "summary": {"track_ids": [1], "prediction_rows": 10},
                }
                for stream_id in stream_ids
            },
        }
        for cycle in range(2)
    ]
    return {
        "status": "pass",
        "checkpoint_resolution": {
            "checkpoint_id": "public_v2_bytetrack_20260710",
            "fallback_used": False,
        },
        "metrics": {
            "expected_frames": 300,
            "frames_processed": 300,
            "failed_updates": 1,
            "capacity_rejections": 0,
            "active_streams": 3,
            "model_load_count": 1,
            "inference_failures": 0,
            "missing_stream_id_predictions": 0,
            "processing_fps": 25.0,
            "rss_peak_growth_mb": 2.0,
            "gpu_peak_growth_mb": 1.0,
            "per_stream_expected_frames": {stream_id: 100 for stream_id in stream_ids},
            "per_stream_processed_frames": {stream_id: 100 for stream_id in stream_ids},
            "fault_injections": 1,
            "isolated_faults": 1,
            "fault_recoveries": 1,
            "unexpected_errors": 0,
            "fault_events": [
                {
                    "observed_exception": "FrameOrderError",
                    "error_code": "frame_order",
                    "target_retry_succeeded": True,
                    "peer_streams_succeeded": True,
                    "peer_reset_counts_unchanged": True,
                    "isolated": True,
                }
            ],
            "runtime_instance_ids": ["runtime-1"],
            "per_stream_runtime_instance_ids": {
                stream_id: "runtime-1" for stream_id in stream_ids
            },
            "snapshot_mode": "quiescent",
            "snapshot_started_at": 10.0,
            "snapshot_finished_at": 11.0,
            "per_stream_cycle_signatures": signatures,
        },
        "gates": {
            "expected_streams": 3,
            "min_processing_fps": 10.0,
            "max_rss_growth_mb": 64.0,
            "max_gpu_growth_mb": 64.0,
            "max_model_load_count": 1,
            "require_per_stream_reproducibility": True,
            "require_fault_isolation": True,
            "min_isolated_faults": 1,
            "require_shared_runtime_identity": True,
            "require_quiescent_snapshot": True,
        },
    }


def write_complete_multistream_report(root: Path) -> Path:
    path = (
        root
        / "outputs"
        / "diagnostics"
        / "multistream_stability_public_v2_bytetrack"
        / "multistream_stability_report.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(complete_multistream_payload()),
        encoding="utf-8",
    )
    return path


def test_multistream_summary_requires_signatures_fault_runtime_and_quiescence(self) -> None:
    module = load_acceptance_module()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = write_complete_multistream_report(root)
        complete = module.summarize_multistream_stability(root)
        payload = json.loads(path.read_text(encoding="utf-8"))

        payload["metrics"].pop("per_stream_cycle_signatures")
        path.write_text(json.dumps(payload), encoding="utf-8")
        missing_signatures = module.summarize_multistream_stability(root)

        payload = complete_multistream_payload()
        payload["metrics"]["isolated_faults"] = 0
        path.write_text(json.dumps(payload), encoding="utf-8")
        missing_isolation = module.summarize_multistream_stability(root)

        payload = complete_multistream_payload()
        payload["metrics"]["runtime_instance_ids"] = ["one", "two"]
        path.write_text(json.dumps(payload), encoding="utf-8")
        duplicate_runtime = module.summarize_multistream_stability(root)

        payload = complete_multistream_payload()
        payload["metrics"]["snapshot_mode"] = "live"
        path.write_text(json.dumps(payload), encoding="utf-8")
        live_snapshot = module.summarize_multistream_stability(root)

    self.assertEqual(complete["status"], "pass")
    self.assertEqual(missing_signatures["status"], "fail")
    self.assertEqual(missing_isolation["status"], "fail")
    self.assertEqual(duplicate_runtime["status"], "fail")
    self.assertEqual(live_snapshot["status"], "fail")
```

- [ ] **Step 2: Run the acceptance test and verify RED**

Run:

```powershell
py -3.11 -m unittest tests.test_acceptance_report.AcceptanceReportTest.test_multistream_summary_requires_signatures_fault_runtime_and_quiescence -v
```

Expected: FAIL because the current summary still passes reports with the new evidence removed.

- [ ] **Step 3: Implement independent acceptance checks**

In `summarize_multistream_stability()`, derive and validate:

```python
fault_injections = int(metrics.get("fault_injections", 0))
isolated_faults = int(metrics.get("isolated_faults", 0))
fault_recoveries = int(metrics.get("fault_recoveries", 0))
unexpected_errors = int(metrics.get("unexpected_errors", -1))
runtime_ids = [str(item) for item in metrics.get("runtime_instance_ids") or []]
per_stream_runtime_ids = dict(metrics.get("per_stream_runtime_instance_ids") or {})
signature_cycles = list(metrics.get("per_stream_cycle_signatures") or [])
expected_stream_ids = sorted(expected_by_stream)

signature_coverage_ok = len(signature_cycles) >= 2 and all(
    sorted(dict(cycle.get("streams") or {})) == expected_stream_ids
    and all(
        str(item.get("sha256") or "") and dict(item.get("summary") or {})
        for item in dict(cycle.get("streams") or {}).values()
    )
    for cycle in signature_cycles
)
signature_reproducible = signature_coverage_ok and all(
    len(
        {
            dict(cycle["streams"])[stream_id]["sha256"]
            for cycle in signature_cycles
        }
    ) == 1
    for stream_id in expected_stream_ids
)
shared_runtime_ok = (
    len(runtime_ids) == 1
    and sorted(per_stream_runtime_ids) == expected_stream_ids
    and set(per_stream_runtime_ids.values()) == {runtime_ids[0]}
)
fault_evidence_ok = (
    fault_injections >= 1
    and isolated_faults == fault_injections
    and fault_recoveries == fault_injections
    and unexpected_errors == 0
    and len(metrics.get("fault_events") or []) == fault_injections
    and all(
        item.get("observed_exception") == "FrameOrderError"
        and item.get("error_code") == "frame_order"
        and bool(item.get("target_retry_succeeded"))
        and bool(item.get("peer_streams_succeeded"))
        and bool(item.get("peer_reset_counts_unchanged"))
        and bool(item.get("isolated"))
        for item in metrics.get("fault_events") or []
    )
)
quiescent_ok = (
    metrics.get("snapshot_mode") == "quiescent"
    and metrics.get("snapshot_started_at") is not None
    and metrics.get("snapshot_finished_at") is not None
)
```

Add these booleans to the existing `passed` expression, and replace its current `failed_updates == 0` term with `failed_updates == fault_injections`; otherwise the deliberately injected and fully recovered failure would be rejected twice. Return `isolated_faults`, `signature_streams`, `runtime_instance_count`, and `snapshot_mode` so the acceptance artifact is auditable.

- [ ] **Step 4: Update testing/status documentation without overstating readiness**

Document the exact fault injection, signature, runtime ID, and quiescent snapshot requirements. State that one expected frame-order failure is deliberately present and fully accounted; do not document `failed_updates == 0` after Task 4. Retain the warning that multi-stream forward remains serialized and is not production pressure certification.

- [ ] **Step 5: Run acceptance, health, and report tests and verify GREEN**

Run:

```powershell
py -3.11 -m unittest tests.test_multistream_stability tests.test_acceptance_report tests.test_health_check -v
```

Expected: all tests PASS; incomplete legacy multistream reports fail closed.

- [ ] **Step 6: Commit Task 5**

```powershell
git add scripts/generate_acceptance_report.py tests/test_acceptance_report.py docs/TESTING.md docs/STATUS.md
git diff --cached --check
git commit -m "test: 收紧多流验收证据"
```

### Task 6: Audit and integrate the preserved M1 working-tree changes

**Files:**
- Audit and, if required, modify: `AGENTS.md`
- Audit and, if required, modify: `README.md`
- Audit and, if required, modify: `configs/README.md`
- Audit and, if required, modify: `configs/serving_regression_public_v2_bytetrack.yaml`
- Audit and, if required, modify: `docs/HANDOFF.md`
- Audit and, if required, modify: `docs/PLANNING.md`
- Audit and, if required, modify: `docs/README.md`
- Audit and, if required, modify: `docs/REQUIREMENTS.md`
- Audit and, if required, modify: `scripts/README.md`
- Audit and, if required, modify: `scripts/health_check.py`
- Audit and, if required, modify: `src/serving/__init__.py`
- Audit and, if required, modify: `src/tracking/byte_track.py`
- Audit and, if required, modify: `tests/test_byte_track.py`
- Audit and, if required, modify: `tests/test_checkpoint_registry.py`
- Audit and, if required, modify: `tests/test_health_check.py`

**Interfaces:**
- Consumes: Tasks 1–5 commits and the original protected dirty diff.
- Produces: one coherent M1 history in which every remaining tracked/untracked change is either included with direct verification or deliberately left unstaged with a written reason.

- [ ] **Step 1: Review every remaining diff against the M1 spec**

Run:

```powershell
git status --short
git diff -- AGENTS.md README.md configs docs scripts src tests
git diff --check
```

Expected: no whitespace errors. Every remaining change must map to shared runtime, multi-stream serving, ByteTrack instance ID isolation, strict health/acceptance integration, or matching documentation. Do not absorb any unrelated change merely to make the worktree clean.

- [ ] **Step 2: Verify ByteTrack instance isolation and registry/health integration**

Run:

```powershell
py -3.11 -m unittest tests.test_byte_track tests.test_checkpoint_registry tests.test_health_check -v
```

Expected: all tests PASS; the instance-scoped ByteTrack regression, checkpoint contract, and multi-stream health entry remain covered.

- [ ] **Step 3: Run the complete unit suite**

Run:

```powershell
py -3.11 -m unittest discover tests
```

Expected: all tests PASS with zero errors and zero failures.

- [ ] **Step 4: Run the fresh strict system gate**

Run:

```powershell
py -3.11 scripts/health_check.py --profile full --strict --device auto
```

Expected: exit code 0; all named checks PASS with no SKIP. The multistream report contains one accounted fault, identical per-stream signatures across cycles, one runtime identity, and a quiescent snapshot.

- [ ] **Step 5: Regenerate and inspect acceptance evidence**

Run:

```powershell
py -3.11 scripts/generate_acceptance_report.py
```

Expected: multistream acceptance is `pass`; overall acceptance may remain `ready_with_warnings` only because the separately scoped manual review is still pending. The report must not claim production or safety readiness.

- [ ] **Step 6: Commit only verified remaining M1 files**

Stage the exact remaining M1 paths identified in Step 1, confirm the staged diff contains no design-plan files or unrelated assets, then commit:

```powershell
git add AGENTS.md README.md configs/README.md configs/serving_regression_public_v2_bytetrack.yaml docs/HANDOFF.md docs/PLANNING.md docs/README.md docs/REQUIREMENTS.md scripts/README.md scripts/health_check.py src/serving/__init__.py src/tracking/byte_track.py tests/test_byte_track.py tests/test_checkpoint_registry.py tests/test_health_check.py
git diff --cached --check
git commit -m "feat: 完善多流共享模型服务与 ByteTrack ID 隔离"
```

Expected: commit succeeds; generated `datasets/`, `outputs/`, checkpoints, videos, and weights remain untracked/ignored.

- [ ] **Step 7: Run final M1 branch verification**

Run:

```powershell
git status --short --branch
git diff --check
py -3.11 -m unittest discover tests
```

Expected: no uncommitted M1 source/config/test/doc changes remain; unit tests pass. Any deliberately deferred unrelated change is explicitly listed in the task report.

## Plan Self-Review Checklist

- Spec coverage: Tasks 1–5 cover all six M1 problem statements; Task 6 covers integration of the protected pre-existing milestone and final strict verification.
- Placeholder scan: every code-changing step includes concrete code, commands, and expected output.
- Type consistency: runtime identity is always `runtime_instance_id: str`; formal snapshots use `snapshot_mode`; signatures use `per_stream_cycle_signatures`; faults use `fault_injections`, `isolated_faults`, `fault_recoveries`, and `unexpected_errors`.
- Locking rule: no method holds the service lock while waiting for a slot lock; close and quiescent snapshot block admission, wait for active operations, then collect/reset.
- Scope rule: idsafe-v2 data, model retraining, cross-stream batching, packaging, and manual labeling remain outside M1 and continue in later program milestones.
