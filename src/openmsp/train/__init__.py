"""Colab AI Ultra 24h-resilient SFT and Multi-Turn GRPO (RLVR) training stack."""

from openmsp.train.checkpoint_manager import (
    AtomicCheckpointSyncCallback,
    CheckpointIntegrityError,
    CheckpointManifest,
    CompositeCheckpointStore,
    GCSCheckpointStore,
    HFHubCheckpointStore,
    LocalDirectoryStore,
    WallClockBudgetCallback,
    auto_resume_checkpoint,
    compute_checkpoint_sha256,
    restore_completed_artifact,
    sync_final_artifact,
)
from openmsp.train.model_registry import (
    MODEL_REGISTRY,
    HardwareProfile,
    ModelSpec,
    detect_hardware_profile,
    get_model_spec,
)

__all__ = [
    "AtomicCheckpointSyncCallback",
    "CheckpointIntegrityError",
    "CheckpointManifest",
    "CompositeCheckpointStore",
    "GCSCheckpointStore",
    "HFHubCheckpointStore",
    "HardwareProfile",
    "LocalDirectoryStore",
    "MODEL_REGISTRY",
    "ModelSpec",
    "WallClockBudgetCallback",
    "auto_resume_checkpoint",
    "compute_checkpoint_sha256",
    "detect_hardware_profile",
    "get_model_spec",
    "restore_completed_artifact",
    "sync_final_artifact",
]
