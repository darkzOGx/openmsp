"""Shared lightweight RMM/Asset/KB companion store for PSA adapters & offline mock demos."""

from __future__ import annotations

from typing import Any

from openmsp.gym.scenarios import generate_scenarios
from openmsp.gym.world import MSPWorldBackend
from openmsp.schema.tools import DiagnosticCheck, OSType, RemediationAction


class DefaultRMMCompanion:
    """Provides asset, auth, KB, and RMM capabilities alongside a standalone PSA ticket adapter."""

    def __init__(self, seed_template_id: str = "win_train_spooler_corrupt", ticket_id: str = "JSM-101") -> None:
        scenarios = generate_scenarios(split="train", count=36, seed=42)
        chosen = next((s for s in scenarios if s.template_id == seed_template_id), scenarios[0])
        chosen.ticket.ticket_id = ticket_id
        self.world = MSPWorldBackend(chosen)

    @property
    def device_id(self) -> str:
        return self.world.device.device_id

    @property
    def user_id(self) -> str:
        return self.world.user.user_id

    def get_device(self, device_id: str) -> dict[str, Any]:
        return self.world.get_device(device_id)

    def get_user_auth_state(self, user_id: str) -> dict[str, Any]:
        return self.world.get_user_auth_state(user_id)

    def search_runbooks(self, query: str, os_filter: OSType | None = None) -> dict[str, Any]:
        return self.world.search_runbooks(query, os_filter)

    def run_diagnostic(self, device_id: str, check: DiagnosticCheck) -> dict[str, Any]:
        return self.world.run_diagnostic(device_id, check)

    def verify_user_identity(self, user_id: str, method: str = "out_of_band_push_or_callback") -> dict[str, Any]:
        return self.world.verify_user_identity(user_id, method)

    def execute_action(
        self,
        ticket_id: str,
        device_id: str,
        action: RemediationAction,
        user_id: str | None = None,
        approval_id: str | None = None,
    ) -> dict[str, Any]:
        return self.world.execute_action(ticket_id, device_id, action, user_id, approval_id)

    def peek_device_os(self, device_id: str) -> OSType | None:
        return self.world.peek_device_os(device_id)
