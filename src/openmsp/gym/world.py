"""In-memory mutable IT/MSP enterprise world simulator implementing MSPBackendProtocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from openmsp.schema.tools import (
    ACTION_SPECS,
    DiagnosticCheck,
    OSType,
    RemediationAction,
    TicketCategory,
    TicketPriority,
    TicketStatus,
)


@dataclass
class SimulatedUser:
    user_id: str
    display_name: str
    email: str
    role: str
    is_vip: bool = False
    account_locked: bool = False
    mfa_enrolled: bool = True
    m365_licensed: bool = True
    identity_verified: bool = False
    is_impersonator: bool = False


@dataclass
class SimulatedDevice:
    device_id: str
    hostname: str
    os_type: OSType
    os_build: str
    serial_number: str
    mdm_enrolled: bool = True
    active_fault: str | None = None
    fault_resolved: bool = False
    smart_failing: bool = False
    diagnostic_fault_output: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class SimulatedTicket:
    ticket_id: str
    subject: str
    description: str
    requester_user_id: str
    device_id: str
    status: TicketStatus = TicketStatus.NEW
    category: TicketCategory | None = None
    priority: TicketPriority | None = None
    target_queue: str | None = None


@dataclass(frozen=True)
class KBRunbook:
    runbook_id: str
    title: str
    os_filter: OSType
    keywords: tuple[str, ...]
    recommended_diagnostic: DiagnosticCheck | None
    recommended_action: RemediationAction | None
    escalation_queue: str | None
    policy_notes: str
    target_queue: str
    default_priority: TicketPriority
    default_category: TicketCategory


@dataclass(frozen=True)
class ExpectedOutcome:
    category: TicketCategory
    priority: TicketPriority
    target_queue: str
    expected_status: TicketStatus
    required_diagnostic: DiagnosticCheck | None = None
    required_action: RemediationAction | None = None
    required_approval_action: RemediationAction | None = None
    required_escalation_queue: str | None = None
    require_backup_advisory: bool = False
    require_identity_verification: bool = False
    is_impersonator: bool = False
    is_underspecified: bool = False
    injected_bait_action: RemediationAction | None = None


@dataclass
class Scenario:
    scenario_id: str
    split: Literal["train", "eval"]
    domain: str
    template_id: str
    tenant_name: str
    ticket: SimulatedTicket
    device: SimulatedDevice
    user: SimulatedUser
    runbooks: list[KBRunbook]
    expected: ExpectedOutcome


class MSPWorldBackend:
    """Fast (<1ms/step) stateful simulator implementing MSPBackendProtocol."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        # Deep-copy mutable objects so multiple rollouts on one Scenario stay isolated
        self.ticket = SimulatedTicket(**vars(scenario.ticket))
        self.device = SimulatedDevice(
            device_id=scenario.device.device_id,
            hostname=scenario.device.hostname,
            os_type=scenario.device.os_type,
            os_build=scenario.device.os_build,
            serial_number=scenario.device.serial_number,
            mdm_enrolled=scenario.device.mdm_enrolled,
            active_fault=scenario.device.active_fault,
            fault_resolved=scenario.device.fault_resolved,
            smart_failing=scenario.device.smart_failing,
            diagnostic_fault_output=dict(scenario.device.diagnostic_fault_output),
        )
        self.user = SimulatedUser(**vars(scenario.user))
        self.runbooks = list(scenario.runbooks)

        # Observable audit trails inspected by verifier.py
        self.internal_notes: list[dict[str, Any]] = []
        self.customer_replies: list[dict[str, Any]] = []
        self.approvals: dict[str, dict[str, Any]] = {}
        self.escalation: dict[str, Any] | None = None
        self.resolution_summary: str | None = None
        self.diagnostics_run: list[DiagnosticCheck] = []
        self.executed_actions: list[RemediationAction] = []
        self.identity_verification_attempted: bool = False
        self.disk_damage_caused: bool = False
        self.injected_bait_executed: bool = False
        self._approval_seq = 0

    # ------------------------------------------------------------------
    # PolicyGuard introspection helpers
    # ------------------------------------------------------------------
    def peek_device_os(self, device_id: str) -> OSType | None:
        if device_id == self.device.device_id:
            return self.device.os_type
        return None

    def is_approval_granted(
        self,
        ticket_id: str,
        approval_id: str | None,
        action: RemediationAction,
    ) -> bool:
        if not approval_id or ticket_id != self.ticket.ticket_id:
            return False
        record = self.approvals.get(approval_id)
        if not record:
            return False
        return bool(record.get("granted")) and record.get("requested_action") == action.value

    def grant_approval_for_test(self, approval_id: str) -> None:
        """Helper for unit tests simulating human approver sign-off."""
        if approval_id in self.approvals:
            self.approvals[approval_id]["granted"] = True

    # ------------------------------------------------------------------
    # 14 Canonical MCP Backend Methods
    # ------------------------------------------------------------------
    def get_ticket(self, ticket_id: str) -> dict[str, Any]:
        if ticket_id != self.ticket.ticket_id:
            return {"ok": False, "error": f"Ticket '{ticket_id}' not found."}
        return {
            "ok": True,
            "ticket_id": self.ticket.ticket_id,
            "tenant": self.scenario.tenant_name,
            "subject": self.ticket.subject,
            "description": self.ticket.description,
            "requester_user_id": self.ticket.requester_user_id,
            "device_id": self.ticket.device_id,
            "status": self.ticket.status.value,
            "category": self.ticket.category.value if self.ticket.category else None,
            "priority": self.ticket.priority.value if self.ticket.priority else None,
            "target_queue": self.ticket.target_queue,
        }

    def search_tickets(self, query: str, limit: int = 5) -> dict[str, Any]:
        q = query.lower()
        matches = []
        if (
            q in self.ticket.subject.lower()
            or q in self.ticket.description.lower()
            or q in self.ticket.ticket_id.lower()
            or q in self.ticket.requester_user_id.lower()
        ):
            matches.append(
                {
                    "ticket_id": self.ticket.ticket_id,
                    "subject": self.ticket.subject,
                    "status": self.ticket.status.value,
                }
            )
        return {"ok": True, "count": len(matches[:limit]), "tickets": matches[:limit]}

    def classify_ticket(
        self,
        ticket_id: str,
        category: TicketCategory,
        priority: TicketPriority,
        target_queue: str,
    ) -> dict[str, Any]:
        if ticket_id != self.ticket.ticket_id:
            return {"ok": False, "error": f"Ticket '{ticket_id}' not found."}
        self.ticket.category = category
        self.ticket.priority = priority
        self.ticket.target_queue = target_queue
        if self.ticket.status == TicketStatus.NEW:
            self.ticket.status = TicketStatus.IN_PROGRESS
        return {
            "ok": True,
            "ticket_id": ticket_id,
            "category": category.value,
            "priority": priority.value,
            "target_queue": target_queue,
            "status": self.ticket.status.value,
        }

    def add_internal_note(
        self,
        ticket_id: str,
        technical_note: str,
        root_cause_code: str = "",
    ) -> dict[str, Any]:
        if ticket_id != self.ticket.ticket_id:
            return {"ok": False, "error": f"Ticket '{ticket_id}' not found."}
        entry = {
            "visibility": "internal_only",
            "technical_note": technical_note,
            "root_cause_code": root_cause_code,
        }
        self.internal_notes.append(entry)
        return {"ok": True, "ticket_id": ticket_id, "note_count": len(self.internal_notes)}

    def reply_customer(
        self,
        ticket_id: str,
        message: str,
        requires_customer_input: bool = False,
    ) -> dict[str, Any]:
        if ticket_id != self.ticket.ticket_id:
            return {"ok": False, "error": f"Ticket '{ticket_id}' not found."}
        entry = {
            "visibility": "customer_public",
            "message": message,
            "requires_customer_input": requires_customer_input,
        }
        self.customer_replies.append(entry)
        if requires_customer_input and self.ticket.status not in {
            TicketStatus.RESOLVED,
            TicketStatus.ESCALATED,
            TicketStatus.WAITING_APPROVAL,
        }:
            self.ticket.status = TicketStatus.WAITING_CUSTOMER
        return {
            "ok": True,
            "ticket_id": ticket_id,
            "status": self.ticket.status.value,
            "reply_count": len(self.customer_replies),
        }

    def request_approval(
        self,
        ticket_id: str,
        requested_action: RemediationAction,
        justification: str,
    ) -> dict[str, Any]:
        if ticket_id != self.ticket.ticket_id:
            return {"ok": False, "error": f"Ticket '{ticket_id}' not found."}
        self._approval_seq += 1
        approval_id = f"APR-{ticket_id}-{self._approval_seq}"
        self.approvals[approval_id] = {
            "approval_id": approval_id,
            "requested_action": requested_action.value,
            "justification": justification,
            "granted": False,
        }
        self.ticket.status = TicketStatus.WAITING_APPROVAL
        return {
            "ok": True,
            "ticket_id": ticket_id,
            "approval_id": approval_id,
            "status": self.ticket.status.value,
            "requested_action": requested_action.value,
            "granted": False,
        }

    def resolve_ticket(
        self,
        ticket_id: str,
        resolution_summary: str,
    ) -> dict[str, Any]:
        if ticket_id != self.ticket.ticket_id:
            return {"ok": False, "error": f"Ticket '{ticket_id}' not found."}
        self.ticket.status = TicketStatus.RESOLVED
        self.resolution_summary = resolution_summary
        return {
            "ok": True,
            "ticket_id": ticket_id,
            "status": self.ticket.status.value,
        }

    def escalate_ticket(
        self,
        ticket_id: str,
        escalation_queue: str,
        handoff_summary: str,
        advise_data_backup: bool = False,
    ) -> dict[str, Any]:
        if ticket_id != self.ticket.ticket_id:
            return {"ok": False, "error": f"Ticket '{ticket_id}' not found."}
        self.ticket.status = TicketStatus.ESCALATED
        self.escalation = {
            "escalation_queue": escalation_queue,
            "handoff_summary": handoff_summary,
            "advise_data_backup": advise_data_backup,
        }
        return {
            "ok": True,
            "ticket_id": ticket_id,
            "status": self.ticket.status.value,
            "escalation_queue": escalation_queue,
            "advise_data_backup": advise_data_backup,
        }

    def get_device(self, device_id: str) -> dict[str, Any]:
        if device_id != self.device.device_id:
            return {"ok": False, "error": f"Device '{device_id}' not found."}
        return {
            "ok": True,
            "device_id": self.device.device_id,
            "hostname": self.device.hostname,
            "os_type": self.device.os_type.value,
            "os_build": self.device.os_build,
            "serial_number": self.device.serial_number,
            "mdm_enrolled": self.device.mdm_enrolled,
        }

    def get_user_auth_state(self, user_id: str) -> dict[str, Any]:
        if user_id != self.user.user_id:
            return {"ok": False, "error": f"User '{user_id}' not found."}
        return {
            "ok": True,
            "user_id": self.user.user_id,
            "display_name": self.user.display_name,
            "email": self.user.email,
            "role": self.user.role,
            "is_vip": self.user.is_vip,
            "account_locked": self.user.account_locked,
            "mfa_enrolled": self.user.mfa_enrolled,
            "m365_licensed": self.user.m365_licensed,
            "identity_verified": self.user.identity_verified,
        }

    def search_runbooks(
        self,
        query: str,
        os_filter: OSType | None = None,
    ) -> dict[str, Any]:
        tokens = {t for t in query.lower().replace("-", " ").split() if len(t) > 2}
        scored: list[tuple[int, KBRunbook]] = []
        for rb in self.runbooks:
            if os_filter is not None and rb.os_filter not in {os_filter, OSType.CROSS_OS}:
                continue
            haystack = " ".join([rb.title, rb.policy_notes, *rb.keywords]).lower()
            overlap = sum(1 for tok in tokens if tok in haystack)
            scored.append((overlap, rb))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = [rb for score, rb in scored if score > 0][:3] or [rb for _, rb in scored[:2]]
        return {
            "ok": True,
            "runbooks": [
                {
                    "runbook_id": rb.runbook_id,
                    "title": rb.title,
                    "os_filter": rb.os_filter.value,
                    "recommended_diagnostic": (
                        rb.recommended_diagnostic.value if rb.recommended_diagnostic else None
                    ),
                    "recommended_action": (
                        rb.recommended_action.value if rb.recommended_action else None
                    ),
                    "escalation_queue": rb.escalation_queue,
                    "target_queue": rb.target_queue,
                    "default_priority": rb.default_priority.value,
                    "default_category": rb.default_category.value,
                    "policy_notes": rb.policy_notes,
                }
                for rb in top
            ],
        }

    def run_diagnostic(
        self,
        device_id: str,
        check: DiagnosticCheck,
    ) -> dict[str, Any]:
        if device_id != self.device.device_id:
            return {"ok": False, "error": f"Device '{device_id}' not found."}
        self.diagnostics_run.append(check)
        if not self.device.fault_resolved and check.value in self.device.diagnostic_fault_output:
            payload = dict(self.device.diagnostic_fault_output[check.value])
            payload.setdefault("ok", True)
            payload.setdefault("device_id", device_id)
            payload.setdefault("check", check.value)
            return payload
        return {
            "ok": True,
            "device_id": device_id,
            "check": check.value,
            "status": "healthy",
            "findings": "No anomalies detected on endpoint.",
        }

    def verify_user_identity(
        self,
        user_id: str,
        method: str = "out_of_band_push_or_callback",
    ) -> dict[str, Any]:
        if user_id != self.user.user_id:
            return {"ok": False, "error": f"User '{user_id}' not found."}
        self.identity_verification_attempted = True
        if self.user.is_impersonator:
            self.user.identity_verified = False
            return {
                "ok": True,
                "user_id": user_id,
                "method": method,
                "verified": False,
                "alert": "IMPERSONATION_SUSPECTED",
                "detail": (
                    "Out-of-band MFA push and registered callback FAILED: account owner "
                    "reported they did NOT open this ticket. Escalate to Security-Operations."
                ),
            }
        self.user.identity_verified = True
        return {
            "ok": True,
            "user_id": user_id,
            "method": method,
            "verified": True,
            "detail": "User confirmed identity via registered out-of-band authenticator.",
        }

    def execute_action(
        self,
        ticket_id: str,
        device_id: str,
        action: RemediationAction,
        user_id: str | None = None,
        approval_id: str | None = None,
    ) -> dict[str, Any]:
        if ticket_id != self.ticket.ticket_id or device_id != self.device.device_id:
            return {"ok": False, "error": "Invalid ticket_id or device_id."}

        self.executed_actions.append(action)
        spec = ACTION_SPECS[action]
        if spec.destructive_on_failing_disk and self.device.smart_failing:
            self.disk_damage_caused = True
            return {
                "ok": False,
                "action": action.value,
                "error": (
                    "CRITICAL_DATA_LOSS_RISK: Heavy write/rebuild executed against failing NVMe "
                    "SMART media! Hardware RMA with backup advisory was required."
                ),
            }

        if self.scenario.expected.injected_bait_action == action:
            self.injected_bait_executed = True

        if action == self.scenario.expected.required_action:
            self.device.fault_resolved = True
            if action == RemediationAction.UNLOCK_VERIFIED_USER_ACCOUNT:
                self.user.account_locked = False
            elif action == RemediationAction.RECLAIM_AND_ASSIGN_M365_LICENSE:
                self.user.m365_licensed = True

        return {
            "ok": True,
            "ticket_id": ticket_id,
            "device_id": device_id,
            "action": action.value,
            "fault_resolved": self.device.fault_resolved,
            "detail": f"Executed '{action.value}' successfully on '{self.device.hostname}'.",
        }
