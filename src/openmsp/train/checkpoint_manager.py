"""24h-cutoff-proof Colab checkpointing: 22.5h self-stop, SHA-256 manifests, and GCS/HF Hub sync."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

MANIFEST_FILENAME = "latest_verified_checkpoint.json"


class CheckpointIntegrityError(RuntimeError):
    """Raised when a downloaded checkpoint fails SHA-256 manifest verification."""


class CheckpointManifest(BaseModel):
    run_id: str
    stage: Literal["sft", "grpo"]
    model_key: str
    checkpoint_name: str
    global_step: int
    elapsed_hours: float
    status: Literal["IN_PROGRESS", "HANDOFF_READY", "COMPLETED"]
    files_sha256: dict[str, str] = Field(default_factory=dict)
    final_artifact_name: str | None = None
    final_artifact_sha256: dict[str, str] = Field(default_factory=dict)
    updated_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


def compute_checkpoint_sha256(ckpt_dir: Path) -> dict[str, str]:
    """Compute deterministic relative-path SHA-256 hashes for every file in a checkpoint folder."""
    digests: dict[str, str] = {}
    for file_path in sorted(p for p in ckpt_dir.rglob("*") if p.is_file()):
        rel = file_path.relative_to(ckpt_dir).as_posix()
        h = hashlib.sha256()
        with file_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        digests[rel] = h.hexdigest()
    return digests


@runtime_checkable
class CheckpointStoreProtocol(Protocol):
    def upload_checkpoint_dir(self, local_dir: Path, checkpoint_name: str) -> None: ...

    def write_manifest(self, manifest: CheckpointManifest) -> None: ...

    def read_manifest(self) -> CheckpointManifest | None: ...

    def download_checkpoint_dir(self, checkpoint_name: str, destination_dir: Path) -> Path: ...


class LocalDirectoryStore:
    """Durable filesystem/Google Drive checkpoint backend (also used for deterministic local tests)."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def upload_checkpoint_dir(self, local_dir: Path, checkpoint_name: str) -> None:
        target = self.root_dir / checkpoint_name
        tmp = self.root_dir / f".tmp_{checkpoint_name}_{int(time.time() * 1000)}"
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(local_dir, tmp)
        if target.exists():
            shutil.rmtree(target)
        tmp.rename(target)

    def write_manifest(self, manifest: CheckpointManifest) -> None:
        target = self.root_dir / MANIFEST_FILENAME
        tmp = self.root_dir / f".tmp_{MANIFEST_FILENAME}"
        tmp.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, target)

    def read_manifest(self) -> CheckpointManifest | None:
        target = self.root_dir / MANIFEST_FILENAME
        if not target.exists():
            return None
        return CheckpointManifest.model_validate_json(target.read_text(encoding="utf-8"))

    def download_checkpoint_dir(self, checkpoint_name: str, destination_dir: Path) -> Path:
        src = self.root_dir / checkpoint_name
        if not src.exists():
            raise FileNotFoundError(f"Checkpoint '{checkpoint_name}' missing in {self.root_dir}")
        dest = Path(destination_dir) / checkpoint_name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        return dest


class GCSCheckpointStore:
    """Pure-Python Google Cloud Storage checkpoint backend (no local gcloud CLI required)."""

    def __init__(self, bucket_name: str, prefix: str = "openmsp/runs", auto_colab_auth: bool = True) -> None:
        self.bucket_name = bucket_name
        self.prefix = prefix.strip("/")
        self._client: Any = None
        self._auto_colab_auth = auto_colab_auth

    def _get_bucket(self) -> Any:
        if self._client is None:
            if self._auto_colab_auth:
                try:
                    from google.colab import auth as colab_auth  # type: ignore[import-not-found]

                    colab_auth.authenticate_user()
                except ImportError:
                    pass
            from google.cloud import storage

            self._client = storage.Client()
        return self._client.bucket(self.bucket_name)

    def _blob_path(self, *parts: str) -> str:
        clean = [p.strip("/") for p in parts if p]
        return "/".join([self.prefix, *clean]) if self.prefix else "/".join(clean)

    def upload_checkpoint_dir(self, local_dir: Path, checkpoint_name: str) -> None:
        bucket = self._get_bucket()
        for file_path in sorted(p for p in local_dir.rglob("*") if p.is_file()):
            rel = file_path.relative_to(local_dir).as_posix()
            blob = bucket.blob(self._blob_path(checkpoint_name, rel))
            blob.upload_from_filename(str(file_path))

    def write_manifest(self, manifest: CheckpointManifest) -> None:
        bucket = self._get_bucket()
        blob = bucket.blob(self._blob_path(MANIFEST_FILENAME))
        blob.upload_from_string(manifest.model_dump_json(indent=2), content_type="application/json")

    def read_manifest(self) -> CheckpointManifest | None:
        bucket = self._get_bucket()
        blob = bucket.blob(self._blob_path(MANIFEST_FILENAME))
        if not blob.exists():
            return None
        return CheckpointManifest.model_validate_json(blob.download_as_text(encoding="utf-8"))

    def download_checkpoint_dir(self, checkpoint_name: str, destination_dir: Path) -> Path:
        bucket = self._get_bucket()
        ckpt_prefix = self._blob_path(checkpoint_name) + "/"
        dest = Path(destination_dir) / checkpoint_name
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        found = False
        for blob in bucket.list_blobs(prefix=ckpt_prefix):
            rel = blob.name[len(ckpt_prefix) :]
            if not rel:
                continue
            out_file = dest / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(str(out_file))
            found = True
        if not found:
            raise FileNotFoundError(f"No checkpoint blobs found at gs://{self.bucket_name}/{ckpt_prefix}")
        return dest


class HFHubCheckpointStore:
    """Hugging Face Hub checkpoint store using huggingface_hub.HfApi."""

    def __init__(self, repo_id: str, token: str | None = None, path_prefix: str = "checkpoints") -> None:
        self.repo_id = repo_id
        self.token = token or os.environ.get("HF_TOKEN")
        self.path_prefix = path_prefix.strip("/")
        self._api: Any = None

    def _get_api(self) -> Any:
        if self._api is None:
            from huggingface_hub import HfApi

            self._api = HfApi(token=self.token)
            self._api.create_repo(repo_id=self.repo_id, repo_type="model", exist_ok=True, private=True)
        return self._api

    def upload_checkpoint_dir(self, local_dir: Path, checkpoint_name: str) -> None:
        api = self._get_api()
        upload_kwargs: dict[str, Any] = {
            "folder_path": str(local_dir),
            "repo_id": self.repo_id,
            "path_in_repo": f"{self.path_prefix}/{checkpoint_name}",
            "commit_message": f"Sync verified checkpoint {checkpoint_name}",
        }
        if checkpoint_name.startswith(("checkpoint-", "final_")):
            # Prune superseded intermediate checkpoint-* folders in the same commit to prevent HF quota bloat
            upload_kwargs["delete_patterns"] = [f"{self.path_prefix}/checkpoint-*/**"]
        api.upload_folder(**upload_kwargs)

    def write_manifest(self, manifest: CheckpointManifest) -> None:
        api = self._get_api()
        api.upload_file(
            path_or_fileobj=manifest.model_dump_json(indent=2).encode("utf-8"),
            path_in_repo=f"{self.path_prefix}/{MANIFEST_FILENAME}",
            repo_id=self.repo_id,
            commit_message=f"Update manifest step={manifest.global_step} status={manifest.status}",
        )
        with suppress(Exception):
            api.super_squash_history(repo_id=self.repo_id, repo_type="model")

    def read_manifest(self) -> CheckpointManifest | None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

        try:
            local_file = hf_hub_download(
                repo_id=self.repo_id,
                filename=f"{self.path_prefix}/{MANIFEST_FILENAME}",
                token=self.token,
            )
            return CheckpointManifest.model_validate_json(Path(local_file).read_text(encoding="utf-8"))
        except (EntryNotFoundError, RepositoryNotFoundError):
            return None

    def download_checkpoint_dir(self, checkpoint_name: str, destination_dir: Path) -> Path:
        from huggingface_hub import snapshot_download

        dest = Path(destination_dir)
        snapshot_download(
            repo_id=self.repo_id,
            allow_patterns=[f"{self.path_prefix}/{checkpoint_name}/**"],
            local_dir=str(dest),
            token=self.token,
        )
        return dest / self.path_prefix / checkpoint_name


class CompositeCheckpointStore:
    """Mirrors checkpoints atomically to primary (e.g., GCS) and secondary (e.g., HF Hub) stores."""

    def __init__(self, stores: list[CheckpointStoreProtocol]) -> None:
        if not stores:
            raise ValueError("CompositeCheckpointStore requires at least one backing store.")
        self.stores = stores

    def upload_checkpoint_dir(self, local_dir: Path, checkpoint_name: str) -> None:
        for store in self.stores:
            store.upload_checkpoint_dir(local_dir, checkpoint_name)

    def write_manifest(self, manifest: CheckpointManifest) -> None:
        for store in self.stores:
            store.write_manifest(manifest)

    def read_manifest(self) -> CheckpointManifest | None:
        for store in self.stores:
            manifest = store.read_manifest()
            if manifest is not None:
                return manifest
        return None

    def download_checkpoint_dir(self, checkpoint_name: str, destination_dir: Path) -> Path:
        last_err: Exception | None = None
        for store in self.stores:
            try:
                return store.download_checkpoint_dir(checkpoint_name, destination_dir)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        raise RuntimeError(f"All backing stores failed to download '{checkpoint_name}': {last_err}")


def find_latest_local_checkpoint(output_dir: Path) -> tuple[int, Path] | None:
    """Return (global_step, path) for the highest complete local checkpoint-* dir in output_dir."""
    root = Path(output_dir)
    if not root.exists():
        return None
    best: tuple[int, Path] | None = None
    for entry in root.iterdir():
        if not entry.is_dir() or not entry.name.startswith("checkpoint-"):
            continue
        suffix = entry.name.removeprefix("checkpoint-")
        if not suffix.isdigit():
            continue
        if not (entry / "trainer_state.json").exists() or not (entry / "adapter_model.safetensors").exists():
            continue
        step = int(suffix)
        if best is None or step > best[0]:
            best = (step, entry)
    return best


def auto_resume_checkpoint(
    store: CheckpointStoreProtocol,
    local_cache_dir: Path,
    allow_completed: bool = False,
    local_output_dir: Path | None = None,
) -> Path | None:
    """Resume from the newest valid local checkpoint or SHA-256-verified remote checkpoint."""
    local_hit = find_latest_local_checkpoint(local_output_dir) if local_output_dir is not None else None
    manifest = store.read_manifest()
    if manifest is not None and manifest.status == "COMPLETED" and not allow_completed:
        return None
    if local_hit is not None:
        local_step, local_path = local_hit
        if manifest is None or local_step >= manifest.global_step:
            return local_path
    if manifest is None:
        return None

    local_cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = store.download_checkpoint_dir(manifest.checkpoint_name, local_cache_dir)
    actual_hashes = compute_checkpoint_sha256(ckpt_dir)

    if actual_hashes != manifest.files_sha256:
        raise CheckpointIntegrityError(
            f"SHA-256 mismatch restoring '{manifest.checkpoint_name}' (step {manifest.global_step}). "
            f"Expected {len(manifest.files_sha256)} verified files, got mismatched digest map."
        )
    return ckpt_dir


def sync_final_artifact(
    store: CheckpointStoreProtocol,
    local_dir: Path,
    artifact_name: str,
    run_id: str,
    stage: Literal["sft", "grpo"],
    model_key: str,
    global_step: int,
    elapsed_hours: float,
) -> CheckpointManifest:
    """Upload final adapter/artifact with SHA-256 hashes and atomically mark run COMPLETED."""
    local_path = Path(local_dir)
    artifact_hashes = compute_checkpoint_sha256(local_path)
    store.upload_checkpoint_dir(local_path, artifact_name)
    prev = store.read_manifest()
    checkpoint_name = prev.checkpoint_name if prev is not None else artifact_name
    files_sha256 = prev.files_sha256 if (prev is not None and prev.files_sha256) else artifact_hashes
    manifest = CheckpointManifest(
        run_id=run_id,
        stage=stage,
        model_key=model_key,
        checkpoint_name=checkpoint_name,
        global_step=int(global_step),
        elapsed_hours=round(elapsed_hours, 4),
        status="COMPLETED",
        files_sha256=files_sha256,
        final_artifact_name=artifact_name,
        final_artifact_sha256=artifact_hashes,
    )
    store.write_manifest(manifest)
    return manifest


def restore_completed_artifact(
    store: CheckpointStoreProtocol,
    local_target_dir: Path,
) -> Path | None:
    """Restore and SHA-256-verify a completed final artifact onto a fresh Colab VM."""
    manifest = store.read_manifest()
    if manifest is None or manifest.status != "COMPLETED":
        return None

    artifact_name = manifest.final_artifact_name or manifest.checkpoint_name
    expected_hashes = manifest.final_artifact_sha256 or manifest.files_sha256
    target_dir = Path(local_target_dir)

    if target_dir.exists() and compute_checkpoint_sha256(target_dir) == expected_hashes:
        return target_dir

    staging_dir = target_dir.parent / f"_artifact_restore_tmp_{int(time.time() * 1000)}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        downloaded = store.download_checkpoint_dir(artifact_name, staging_dir)
        actual_hashes = compute_checkpoint_sha256(downloaded)
        if actual_hashes != expected_hashes:
            raise CheckpointIntegrityError(
                f"SHA-256 mismatch restoring completed artifact '{artifact_name}' "
                f"(step {manifest.global_step}). Expected {len(expected_hashes)} verified files."
            )
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(downloaded), str(target_dir))
        return target_dir
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Hugging Face Trainer Callbacks (CPU-testable without transformers installed)
# ---------------------------------------------------------------------------

try:
    from transformers import TrainerCallback as _BaseCallback  # type: ignore[import-not-found]
except ImportError:

    class _BaseCallback:  # type: ignore[no-redef]
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            return control

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            return control

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            return control

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            return control


class WallClockBudgetCallback(_BaseCallback):
    """Gracefully triggers checkpoint save & stop before Colab's 24h VM cutoff (default 22.5h)."""

    def __init__(
        self,
        max_hours: float = 22.5,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_hours = max_hours
        self.clock_fn = clock_fn
        self.start_ts: float | None = None
        self.budget_reached: bool = False

    def elapsed_hours(self) -> float:
        if self.start_ts is None:
            return 0.0
        return max(0.0, (self.clock_fn() - self.start_ts) / 3600.0)

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self.start_ts = self.clock_fn()
        self.budget_reached = False
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if self.elapsed_hours() >= self.max_hours:
            self.budget_reached = True
            control.should_save = True
            control.should_training_stop = True
        return control


class AtomicCheckpointSyncCallback(_BaseCallback):
    """Uploads every Trainer checkpoint and atomically publishes a SHA-256 manifest."""

    def __init__(
        self,
        store: CheckpointStoreProtocol,
        run_id: str,
        stage: Literal["sft", "grpo"],
        model_key: str,
        budget_callback: WallClockBudgetCallback,
    ) -> None:
        self.store = store
        self.run_id = run_id
        self.stage = stage
        self.model_key = model_key
        self.budget_callback = budget_callback
        self.last_manifest: CheckpointManifest | None = None

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        ckpt_name = f"checkpoint-{state.global_step}"
        ckpt_dir = Path(args.output_dir) / ckpt_name
        if not ckpt_dir.exists():
            return control

        hashes = compute_checkpoint_sha256(ckpt_dir)
        status: Literal["IN_PROGRESS", "HANDOFF_READY", "COMPLETED"] = (
            "HANDOFF_READY" if self.budget_callback.budget_reached else "IN_PROGRESS"
        )
        manifest = CheckpointManifest(
            run_id=self.run_id,
            stage=self.stage,
            model_key=self.model_key,
            checkpoint_name=ckpt_name,
            global_step=int(state.global_step),
            elapsed_hours=round(self.budget_callback.elapsed_hours(), 4),
            status=status,
            files_sha256=hashes,
        )
        if self.budget_callback.budget_reached:
            self.store.upload_checkpoint_dir(ckpt_dir, ckpt_name)
            self.store.write_manifest(manifest)
            self.last_manifest = manifest
        else:
            try:
                self.store.upload_checkpoint_dir(ckpt_dir, ckpt_name)
                self.store.write_manifest(manifest)
                self.last_manifest = manifest
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[WARN] Non-fatal remote checkpoint sync warning for {ckpt_name}: {exc}",
                    flush=True,
                )
        return control

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if not self.budget_callback.budget_reached:
            base_manifest = self.last_manifest or self.store.read_manifest()
            if base_manifest is not None:
                completed = base_manifest.model_copy(
                    update={
                        "status": "COMPLETED",
                        "global_step": int(state.global_step),
                        "elapsed_hours": round(self.budget_callback.elapsed_hours(), 4),
                        "updated_at_utc": datetime.now(UTC).isoformat(),
                    }
                )
                self.store.write_manifest(completed)
                self.last_manifest = completed
        return control


def build_checkpoint_store(
    local_mirror_dir: Path | None = None,
    gcs_bucket: str | None = None,
    gcs_prefix: str = "openmsp/runs",
    hf_repo_id: str | None = None,
) -> CheckpointStoreProtocol:
    """Assemble a durable composite checkpoint store from configured GCS/HF/local targets."""
    stores: list[CheckpointStoreProtocol] = []
    if gcs_bucket:
        stores.append(GCSCheckpointStore(bucket_name=gcs_bucket, prefix=gcs_prefix))
    if hf_repo_id:
        stores.append(HFHubCheckpointStore(repo_id=hf_repo_id))
    if local_mirror_dir is not None or not stores:
        stores.append(LocalDirectoryStore(local_mirror_dir or Path("checkpoints/store")))
    return stores[0] if len(stores) == 1 else CompositeCheckpointStore(stores)


def summarize_manifest_status(store: CheckpointStoreProtocol) -> str:
    """Return a concise JSON string useful for Antigravity /schedule checkpoint monitors."""
    manifest = store.read_manifest()
    if manifest is None:
        return json.dumps({"status": "NOT_STARTED"})
    return manifest.model_dump_json(indent=2)
