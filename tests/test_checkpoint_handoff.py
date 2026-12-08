"""Tests for Colab 22.5h wall-clock cutoff, atomic SHA-256 checkpoint sync, and resume integrity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from openmsp.train.checkpoint_manager import (
    AtomicCheckpointSyncCallback,
    CheckpointIntegrityError,
    CompositeCheckpointStore,
    LocalDirectoryStore,
    WallClockBudgetCallback,
    auto_resume_checkpoint,
    restore_completed_artifact,
    sync_final_artifact,
)


@dataclass
class _FakeArgs:
    output_dir: str


@dataclass
class _FakeState:
    global_step: int = 0
    max_steps: int = 100


@dataclass
class _FakeControl:
    should_save: bool = False
    should_training_stop: bool = False


class _FakeClock:
    def __init__(self, initial_seconds: float = 0.0) -> None:
        self.now = initial_seconds

    def __call__(self) -> float:
        return self.now


def _write_fake_trainer_checkpoint(output_dir: Path, step: int) -> Path:
    ckpt = output_dir / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "adapter_model.safetensors").write_bytes(f"weights-step-{step}".encode())
    (ckpt / "optimizer.pt").write_bytes(f"opt-step-{step}".encode())
    (ckpt / "scheduler.pt").write_bytes(f"sched-step-{step}".encode())
    (ckpt / "rng_state.pth").write_bytes(f"rng-step-{step}".encode())
    (ckpt / "trainer_state.json").write_text(f'{{"global_step": {step}}}', encoding="utf-8")
    return ckpt


def test_22_5h_wall_clock_handoff_and_exact_step_resume(tmp_path: Path) -> None:
    local_out = tmp_path / "colab_vm_out"
    gcs_sim = LocalDirectoryStore(tmp_path / "gcs_bucket")
    hf_sim = LocalDirectoryStore(tmp_path / "hf_hub")
    store = CompositeCheckpointStore([gcs_sim, hf_sim])

    clock = _FakeClock(0.0)
    budget_cb = WallClockBudgetCallback(max_hours=22.5, clock_fn=clock)
    sync_cb = AtomicCheckpointSyncCallback(
        store=store,
        run_id="qwen3-8b-grpo-v1",
        stage="grpo",
        model_key="qwen3-8b",
        budget_callback=budget_cb,
    )

    args = _FakeArgs(output_dir=str(local_out))
    state = _FakeState(global_step=0, max_steps=100)
    control = _FakeControl()
    budget_cb.on_train_begin(args, state, control)

    # Step 20 at 10 hours: regular IN_PROGRESS checkpoint
    clock.now = 10.0 * 3600.0
    state.global_step = 20
    budget_cb.on_step_end(args, state, control)
    assert control.should_training_stop is False
    _write_fake_trainer_checkpoint(local_out, step=20)
    sync_cb.on_save(args, state, control)
    m20 = store.read_manifest()
    assert m20 is not None
    assert m20.status == "IN_PROGRESS"
    assert m20.global_step == 20

    # Step 45 at 22.51 hours: triggers graceful HANDOFF_READY before 24h cutoff
    clock.now = 22.51 * 3600.0
    state.global_step = 45
    budget_cb.on_step_end(args, state, control)
    assert control.should_save is True
    assert control.should_training_stop is True
    assert budget_cb.budget_reached is True

    _write_fake_trainer_checkpoint(local_out, step=45)
    sync_cb.on_save(args, state, control)
    sync_cb.on_train_end(args, state, control)

    # Verify both mirrored stores received HANDOFF_READY manifest at step 45
    for mirror in (gcs_sim, hf_sim):
        manifest = mirror.read_manifest()
        assert manifest is not None
        assert manifest.status == "HANDOFF_READY"
        assert manifest.global_step == 45
        assert "optimizer.pt" in manifest.files_sha256

    # Fresh Colab VM startup: restore and verify SHA-256 hashes
    fresh_vm_cache = tmp_path / "fresh_colab_vm_cache"
    resumed_path = auto_resume_checkpoint(store, local_cache_dir=fresh_vm_cache)
    assert resumed_path is not None
    assert resumed_path.name == "checkpoint-45"
    assert (resumed_path / "trainer_state.json").read_text(encoding="utf-8") == '{"global_step": 45}'


def test_corrupted_checkpoint_raises_integrity_error(tmp_path: Path) -> None:
    local_out = tmp_path / "vm_out"
    store = LocalDirectoryStore(tmp_path / "remote")
    clock = _FakeClock(0.0)
    budget_cb = WallClockBudgetCallback(max_hours=22.5, clock_fn=clock)
    sync_cb = AtomicCheckpointSyncCallback(
        store=store,
        run_id="integrity-test",
        stage="sft",
        model_key="gemma4-12b",
        budget_callback=budget_cb,
    )
    args = _FakeArgs(output_dir=str(local_out))
    state = _FakeState(global_step=10, max_steps=50)
    control = _FakeControl()
    budget_cb.on_train_begin(args, state, control)

    _write_fake_trainer_checkpoint(local_out, step=10)
    sync_cb.on_save(args, state, control)

    # Corrupt a byte in the remote store
    (tmp_path / "remote" / "checkpoint-10" / "adapter_model.safetensors").write_bytes(b"CORRUPTED!")

    with pytest.raises(CheckpointIntegrityError):
        auto_resume_checkpoint(store, local_cache_dir=tmp_path / "restore_cache")


def test_short_smoke_resume_syncs_and_restores_completed_final_artifact(tmp_path: Path) -> None:
    gcs_sim = LocalDirectoryStore(tmp_path / "gcs_smoke")
    hf_sim = LocalDirectoryStore(tmp_path / "hf_smoke")
    store = CompositeCheckpointStore([gcs_sim, hf_sim])

    # Session 1: stops at step 12 of max_steps=40 under 0.02h smoke handoff guard
    vm1_out = tmp_path / "vm1_out"
    clock1 = _FakeClock(0.0)
    budget1 = WallClockBudgetCallback(max_hours=0.02, clock_fn=clock1)
    sync1 = AtomicCheckpointSyncCallback(
        store=store,
        run_id="openmsp-sft-smoke",
        stage="sft",
        model_key="qwen3-8b",
        budget_callback=budget1,
    )
    args1 = _FakeArgs(output_dir=str(vm1_out))
    state1 = _FakeState(global_step=12, max_steps=40)
    control1 = _FakeControl()
    budget1.on_train_begin(args1, state1, control1)
    clock1.now = 0.025 * 3600.0
    budget1.on_step_end(args1, state1, control1)
    assert budget1.budget_reached is True
    _write_fake_trainer_checkpoint(vm1_out, step=12)
    sync1.on_save(args1, state1, control1)
    sync1.on_train_end(args1, state1, control1)
    assert store.read_manifest() is not None
    assert store.read_manifest().status == "HANDOFF_READY"

    # Session 2: fresh VM resumes step 12 -> 40 without another intermediate on_save
    vm2_out = tmp_path / "vm2_out"
    resumed = auto_resume_checkpoint(store, local_cache_dir=vm2_out / "_resume_cache")
    assert resumed is not None
    assert resumed.name == "checkpoint-12"

    clock2 = _FakeClock(0.0)
    budget2 = WallClockBudgetCallback(max_hours=22.5, clock_fn=clock2)
    sync2 = AtomicCheckpointSyncCallback(
        store=store,
        run_id="openmsp-sft-smoke",
        stage="sft",
        model_key="qwen3-8b",
        budget_callback=budget2,
    )
    args2 = _FakeArgs(output_dir=str(vm2_out))
    state2 = _FakeState(global_step=40, max_steps=40)
    control2 = _FakeControl()
    budget2.on_train_begin(args2, state2, control2)
    clock2.now = 180.0
    sync2.on_train_end(args2, state2, control2)

    # Save & sync final_sft_adapter to both mirrors
    final_dir = vm2_out / "final_sft_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    (final_dir / "adapter_model.safetensors").write_bytes(b"final-sft-step-40")
    (final_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    sync_final_artifact(
        store=store,
        local_dir=final_dir,
        artifact_name="final_sft_adapter",
        run_id="openmsp-sft-smoke",
        stage="sft",
        model_key="qwen3-8b",
        global_step=40,
        elapsed_hours=0.05,
    )

    for mirror in (gcs_sim, hf_sim):
        m = mirror.read_manifest()
        assert m is not None
        assert m.status == "COMPLETED"
        assert m.global_step == 40
        assert m.final_artifact_name == "final_sft_adapter"
        assert "adapter_model.safetensors" in m.final_artifact_sha256

    # Session 3: wiped fresh VM restores verified final_sft_adapter without re-training
    vm3_target = tmp_path / "vm3_out" / "final_sft_adapter"
    restored = restore_completed_artifact(store, vm3_target)
    assert restored == vm3_target
    assert (restored / "adapter_model.safetensors").read_bytes() == b"final-sft-step-40"

    # Tampering in both mirrors triggers CheckpointIntegrityError on fresh restore
    for mirror_dir in (tmp_path / "gcs_smoke", tmp_path / "hf_smoke"):
        (mirror_dir / "final_sft_adapter" / "adapter_model.safetensors").write_bytes(b"TAMPERED")
    with pytest.raises(CheckpointIntegrityError):
        restore_completed_artifact(store, tmp_path / "vm4_out" / "final_sft_adapter")


def test_auto_resume_prefers_newer_local_checkpoint_and_nonfatal_in_progress_sync(tmp_path: Path) -> None:
    local_out = tmp_path / "local_run"
    remote = LocalDirectoryStore(tmp_path / "remote_store")

    # Seed remote at step 4400 and local at newer step 4450
    _write_fake_trainer_checkpoint(local_out, step=4400)
    clock = _FakeClock(0.0)
    budget = WallClockBudgetCallback(max_hours=22.5, clock_fn=clock)
    sync_cb = AtomicCheckpointSyncCallback(
        store=remote,
        run_id="qwen-sft",
        stage="sft",
        model_key="qwen3-8b",
        budget_callback=budget,
    )
    args = _FakeArgs(output_dir=str(local_out))
    state = _FakeState(global_step=4400, max_steps=5016)
    control = _FakeControl()
    budget.on_train_begin(args, state, control)
    sync_cb.on_save(args, state, control)

    # Local disk also saved step 4450 without remote upload
    _write_fake_trainer_checkpoint(local_out, step=4450)
    resumed = auto_resume_checkpoint(
        remote,
        local_cache_dir=tmp_path / "cache",
        local_output_dir=local_out,
    )
    assert resumed == local_out / "checkpoint-4450"

    # Empty local dir falls back cleanly to remote checkpoint-4400
    resumed_remote = auto_resume_checkpoint(
        remote,
        local_cache_dir=tmp_path / "cache2",
        local_output_dir=tmp_path / "empty_local",
    )
    assert resumed_remote is not None
    assert resumed_remote.name == "checkpoint-4400"

    # Transient upload failure is non-fatal during IN_PROGRESS, fatal during HANDOFF_READY
    class _FailingStore(LocalDirectoryStore):
        def upload_checkpoint_dir(self, local_dir: Path, checkpoint_name: str) -> None:
            raise RuntimeError("Simulated HF quota error")

    fail_store = _FailingStore(tmp_path / "fail_store")
    fail_cb = AtomicCheckpointSyncCallback(
        store=fail_store,
        run_id="fail-test",
        stage="sft",
        model_key="qwen3-8b",
        budget_callback=budget,
    )
    state.global_step = 4450
    # IN_PROGRESS (budget_reached == False): must not raise
    fail_cb.on_save(args, state, control)

    # HANDOFF_READY (budget_reached == True): must raise so caller knows handoff sync failed
    budget.budget_reached = True
    with pytest.raises(RuntimeError, match="Simulated HF quota error"):
        fail_cb.on_save(args, state, control)
