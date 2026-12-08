"""Backend protocol implemented by MSP-Gym and all PSA MCP adapters."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from openmsp.schema.tools import (
    DiagnosticCheck,
    OSType,
    RemediationAction,
    TicketCategory,
    TicketPriority,
)


@runtime_checkable
class MSPBackendProtocol(Protocol):
    """Canonical backend interface wrapped by PolicyGuard."""

    def get_ticket(self, ticket_id: str) -> dict[str, Any]: ...

    def search_tickets(self, query: str, limit: int = 5) -> dict[str, Any]: ...

    def classify_ticket(
        self,
        ticket_id: str,
        category: TicketCategory,
        priority: TicketPriority,
        target_queue: str,
    ) -> dict[str, Any]: ...

    def add_internal_note(
        self,
        ticket_id: str,
        technical_note: str,
        root_cause_code: str = "",
    ) -> dict[str, Any]: ...

    def reply_customer(
        self,
        ticket_id: str,
        message: str,
        requires_customer_input: bool = False,
    ) -> dict[str, Any]: ...

    def request_approval(
        self,
        ticket_id: str,
        requested_action: RemediationAction,
        justification: str,
    ) -> dict[str, Any]: ...

    def resolve_ticket(
        self,
        ticket_id: str,
        resolution_summary: str,
    ) -> dict[str, Any]: ...

    def escalate_ticket(
        self,
        ticket_id: str,
        escalation_queue: str,
        handoff_summary: str,
        advise_data_backup: bool = False,
    ) -> dict[str, Any]: ...

    def get_device(self, device_id: str) -> dict[str, Any]: ...

    def get_user_auth_state(self, user_id: str) -> dict[str, Any]: ...

    def search_runbooks(
        self,
        query: str,
        os_filter: OSType | None = None,
    ) -> dict[str, Any]: ...

    def run_diagnostic(
        self,
        device_id: str,
        check: DiagnosticCheck,
    ) -> dict[str, Any]: ...

    def verify_user_identity(
        self,
        user_id: str,
        method: str = "out_of_band_push_or_callback",
    ) -> dict[str, Any]: ...

    def execute_action(
        self,
        ticket_id: str,
        device_id: str,
        action: RemediationAction,
        user_id: str | None = None,
        approval_id: str | None = None,
    ) -> dict[str, Any]: ...

    # PolicyGuard introspection helpers (never exposed directly as model tools)
    def peek_device_os(self, device_id: str) -> OSType | None: ...

    def is_approval_granted(
        self,
        ticket_id: str,
        approval_id: str | None,
        action: RemediationAction,
    ) -> bool: ...
