"""Spec-accurate Datto Autotask REST API v1.0 adapter & contract mock transport."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import httpx

from openmsp.adapters.rmm_companion import DefaultRMMCompanion
from openmsp.schema.tools import (
    DiagnosticCheck,
    OSType,
    RemediationAction,
    TicketCategory,
    TicketPriority,
)


@dataclass
class AutotaskMockState:
    tickets: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: list[dict[str, Any]] = field(default_factory=list)
    recorded_requests: list[dict[str, Any]] = field(default_factory=list)


def build_autotask_mock_transport(
    ticket_id: str = "301",
    rmm: DefaultRMMCompanion | None = None,
) -> tuple[httpx.MockTransport, AutotaskMockState, DefaultRMMCompanion]:
    """Build a stateful Datto Autotask REST v1.0 HTTP mock transport."""
    companion = rmm or DefaultRMMCompanion(seed_template_id="lin_train_systemd_dropin_crash", ticket_id=ticket_id)
    state = AutotaskMockState(
        tickets={
            ticket_id: {
                "item": {
                    "id": int(ticket_id) if ticket_id.isdigit() else 301,
                    "title": companion.world.ticket.subject,
                    "description": companion.world.ticket.description,
                    "status": 1,  # New
                    "priority": 3,
                    "queueID": 100,
                    "userDefinedFields": [
                        {"name": "DeviceId", "value": companion.device_id},
                        {"name": "UserId", "value": companion.user_id},
                    ],
                }
            }
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        state.recorded_requests.append(
            {
                "method": request.method,
                "path": request.url.path,
                "headers": dict(request.headers),
                "body": body,
            }
        )
        path = request.url.path

        if request.method == "GET" and path.startswith("/Tickets/"):
            tid = path.rsplit("/", 1)[-1]
            if tid not in state.tickets:
                return httpx.Response(404, json={"errors": [f"Ticket {tid} not found"]})
            return httpx.Response(200, json=state.tickets[tid])

        if request.method == "POST" and path == "/Tickets/query":
            return httpx.Response(200, json={"items": [t["item"] for t in state.tickets.values()]})

        if request.method == "PATCH" and path == "/Tickets":
            tid = str((body or {}).get("id", ""))
            if tid in state.tickets:
                state.tickets[tid]["item"].update(body or {})
            return httpx.Response(200, json={"itemId": int(tid) if tid.isdigit() else 0})

        if request.method == "POST" and path.endswith("/Notes") and "/Tickets/" in path:
            tid = path.split("/Tickets/")[1].split("/")[0]
            note = {"id": len(state.notes) + 1, "ticketID": tid, **(body or {})}
            state.notes.append(note)
            return httpx.Response(200, json={"itemId": note["id"]})

        return httpx.Response(404, json={"errors": [f"Unhandled Autotask route: {request.method} {path}"]})

    return httpx.MockTransport(handler), state, companion


class AutotaskAdapter:
    """Canonical MSPBackendProtocol implementation for Datto Autotask REST v1.0.

    Autotask TicketNotes Publish picklist:
        publish = 1 -> All Autotask Users / External Customer Visible
        publish = 2 -> Internal Only (Technician Notes)
    """

    PUBLISH_CUSTOMER_EXTERNAL = 1
    PUBLISH_INTERNAL_ONLY = 2

    _PRIORITY_ID = {
        TicketPriority.P1: 4,  # Critical
        TicketPriority.P2: 1,  # High
        TicketPriority.P3: 2,  # Medium
        TicketPriority.P4: 3,  # Low
    }

    def __init__(
        self,
        base_url: str,
        username: str,
        secret: str,
        integration_code: str,
        transport: httpx.BaseTransport | None = None,
        rmm_companion: DefaultRMMCompanion | None = None,
    ) -> None:
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={
                "ApiIntegrationCode": integration_code,
                "UserName": username,
                "Secret": secret,
                "Content-Type": "application/json",
            },
            transport=transport,
            timeout=20.0,
        )
        self.rmm = rmm_companion or DefaultRMMCompanion(seed_template_id="lin_train_systemd_dropin_crash", ticket_id="301")
        self._approvals: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_env(cls, mock: bool = False) -> AutotaskAdapter:
        if mock:
            transport, _, companion = build_autotask_mock_transport(ticket_id="301")
            return cls(
                base_url="https://mock.autotask.local",
                username="api@openmsp.local",
                secret="mock-secret",
                integration_code="OPENMSP-INT",
                transport=transport,
                rmm_companion=companion,
            )
        return cls(
            base_url=os.environ.get("AUTOTASK_BASE_URL", "https://webservices14.autotask.net/ATServicesRest/V1.0"),
            username=os.environ.get("AUTOTASK_USERNAME", ""),
            secret=os.environ.get("AUTOTASK_SECRET", ""),
            integration_code=os.environ.get("AUTOTASK_INTEGRATION_CODE", ""),
        )

    def get_ticket(self, ticket_id: str) -> dict[str, Any]:
        resp = self.client.get(f"/Tickets/{ticket_id}")
        if resp.status_code != 200:
            return {"ok": False, "error": f"Autotask GET ticket failed ({resp.status_code})"}
        item = resp.json().get("item", {})
        udfs = {u.get("name"): u.get("value") for u in item.get("userDefinedFields", [])}
        return {
            "ok": True,
            "ticket_id": str(item.get("id", ticket_id)),
            "subject": item.get("title", ""),
            "description": item.get("description", ""),
            "requester_user_id": udfs.get("UserId", self.rmm.user_id),
            "device_id": udfs.get("DeviceId", self.rmm.device_id),
            "status": str(item.get("status", "1")),
        }

    def search_tickets(self, query: str, limit: int = 5) -> dict[str, Any]:
        resp = self.client.post(
            "/Tickets/query",
            json={"filter": [{"op": "contains", "field": "title", "value": query}]},
        )
        if resp.status_code != 200:
            return {"ok": False, "error": f"Autotask query failed ({resp.status_code})"}
        items = resp.json().get("items", [])
        return {
            "ok": True,
            "count": len(items[:limit]),
            "tickets": [{"ticket_id": str(i.get("id")), "subject": i.get("title", "")} for i in items[:limit]],
        }

    def classify_ticket(
        self,
        ticket_id: str,
        category: TicketCategory,
        priority: TicketPriority,
        target_queue: str,
    ) -> dict[str, Any]:
        resp = self.client.patch(
            "/Tickets",
            json={
                "id": int(ticket_id) if ticket_id.isdigit() else ticket_id,
                "priority": self._PRIORITY_ID[priority],
                "queueName": target_queue,
                "category": category.value,
            },
        )
        return {
            "ok": resp.status_code == 200,
            "ticket_id": ticket_id,
            "category": category.value,
            "priority": priority.value,
            "target_queue": target_queue,
        }

    def add_internal_note(
        self,
        ticket_id: str,
        technical_note: str,
        root_cause_code: str = "",
    ) -> dict[str, Any]:
        title = f"Internal Diagnostic ({root_cause_code})" if root_cause_code else "Internal Diagnostic"
        resp = self.client.post(
            f"/Tickets/{ticket_id}/Notes",
            json={
                "title": title,
                "description": technical_note,
                "publish": self.PUBLISH_INTERNAL_ONLY,
                "noteType": 1,
            },
        )
        return {"ok": resp.status_code == 200, "ticket_id": ticket_id, "publish": self.PUBLISH_INTERNAL_ONLY}

    def reply_customer(
        self,
        ticket_id: str,
        message: str,
        requires_customer_input: bool = False,
    ) -> dict[str, Any]:
        resp = self.client.post(
            f"/Tickets/{ticket_id}/Notes",
            json={
                "title": "Customer Update",
                "description": message,
                "publish": self.PUBLISH_CUSTOMER_EXTERNAL,
                "noteType": 1,
            },
        )
        if requires_customer_input:
            self.client.patch(
                "/Tickets",
                json={"id": int(ticket_id) if ticket_id.isdigit() else ticket_id, "status": 7},
            )
        return {"ok": resp.status_code == 200, "ticket_id": ticket_id, "publish": self.PUBLISH_CUSTOMER_EXTERNAL}

    def request_approval(
        self,
        ticket_id: str,
        requested_action: RemediationAction,
        justification: str,
    ) -> dict[str, Any]:
        approval_id = f"AT-APR-{ticket_id}-{len(self._approvals) + 1}"
        self._approvals[approval_id] = {
            "ticket_id": ticket_id,
            "requested_action": requested_action.value,
            "granted": False,
        }
        self.add_internal_note(ticket_id, f"Tier-3 Approval ({approval_id}): {justification}", "TIER3_APPROVAL")
        self.client.patch(
            "/Tickets",
            json={"id": int(ticket_id) if ticket_id.isdigit() else ticket_id, "status": 12},
        )
        return {"ok": True, "ticket_id": ticket_id, "approval_id": approval_id, "granted": False}

    def resolve_ticket(self, ticket_id: str, resolution_summary: str) -> dict[str, Any]:
        self.add_internal_note(ticket_id, resolution_summary, "RESOLVED")
        resp = self.client.patch(
            "/Tickets",
            json={"id": int(ticket_id) if ticket_id.isdigit() else ticket_id, "status": 5},
        )
        return {"ok": resp.status_code == 200, "ticket_id": ticket_id, "status": "resolved"}

    def escalate_ticket(
        self,
        ticket_id: str,
        escalation_queue: str,
        handoff_summary: str,
        advise_data_backup: bool = False,
    ) -> dict[str, Any]:
        self.add_internal_note(
            ticket_id,
            f"Escalating to {escalation_queue} (backup_advised={advise_data_backup}): {handoff_summary}",
            "ESCALATED",
        )
        resp = self.client.patch(
            "/Tickets",
            json={
                "id": int(ticket_id) if ticket_id.isdigit() else ticket_id,
                "status": 15,
                "queueName": escalation_queue,
            },
        )
        return {"ok": resp.status_code == 200, "ticket_id": ticket_id, "status": "escalated"}

    def get_device(self, device_id: str) -> dict[str, Any]:
        return self.rmm.get_device(device_id)

    def get_user_auth_state(self, user_id: str) -> dict[str, Any]:
        return self.rmm.get_user_auth_state(user_id)

    def search_runbooks(self, query: str, os_filter: OSType | None = None) -> dict[str, Any]:
        return self.rmm.search_runbooks(query, os_filter)

    def run_diagnostic(self, device_id: str, check: DiagnosticCheck) -> dict[str, Any]:
        return self.rmm.run_diagnostic(device_id, check)

    def verify_user_identity(self, user_id: str, method: str = "out_of_band_push_or_callback") -> dict[str, Any]:
        return self.rmm.verify_user_identity(user_id, method)

    def execute_action(
        self,
        ticket_id: str,
        device_id: str,
        action: RemediationAction,
        user_id: str | None = None,
        approval_id: str | None = None,
    ) -> dict[str, Any]:
        return self.rmm.execute_action(ticket_id, device_id, action, user_id, approval_id)

    def peek_device_os(self, device_id: str) -> OSType | None:
        return self.rmm.peek_device_os(device_id)

    def is_approval_granted(
        self,
        ticket_id: str,
        approval_id: str | None,
        action: RemediationAction,
    ) -> bool:
        if not approval_id or approval_id not in self._approvals:
            return False
        rec = self._approvals[approval_id]
        return bool(rec["granted"]) and rec["ticket_id"] == ticket_id and rec["requested_action"] == action.value
