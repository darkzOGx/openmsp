"""Spec-accurate ConnectWise Manage REST v3.0 adapter & contract mock transport."""

from __future__ import annotations

import base64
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
class ConnectWiseMockState:
    tickets: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: list[dict[str, Any]] = field(default_factory=list)
    recorded_requests: list[dict[str, Any]] = field(default_factory=list)


def build_connectwise_mock_transport(
    ticket_id: str = "201",
    rmm: DefaultRMMCompanion | None = None,
) -> tuple[httpx.MockTransport, ConnectWiseMockState, DefaultRMMCompanion]:
    """Build a stateful ConnectWise Manage v3.0 HTTP mock transport."""
    companion = rmm or DefaultRMMCompanion(seed_template_id="mac_train_jamf_mdm_expired", ticket_id=ticket_id)
    state = ConnectWiseMockState(
        tickets={
            ticket_id: {
                "id": int(ticket_id) if ticket_id.isdigit() else 201,
                "summary": companion.world.ticket.subject,
                "initialDescription": companion.world.ticket.description,
                "status": {"name": "New"},
                "priority": {"name": "Priority 3 - Normal Response"},
                "board": {"name": "Service Desk"},
                "customFields": [
                    {"caption": "DeviceId", "value": companion.device_id},
                    {"caption": "UserId", "value": companion.user_id},
                ],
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

        if request.method == "GET" and path.startswith("/service/tickets/"):
            tid = path.rsplit("/", 1)[-1]
            if tid not in state.tickets:
                return httpx.Response(404, json={"message": f"Ticket {tid} not found"})
            return httpx.Response(200, json=state.tickets[tid])

        if request.method == "GET" and path == "/service/tickets":
            return httpx.Response(200, json=list(state.tickets.values()))

        if request.method == "PATCH" and path.startswith("/service/tickets/"):
            tid = path.rsplit("/", 1)[-1]
            if tid in state.tickets and isinstance(body, list):
                for op in body:
                    if op.get("path") == "/status/name":
                        state.tickets[tid]["status"] = {"name": op["value"]}
                    elif op.get("path") == "/board/name":
                        state.tickets[tid]["board"] = {"name": op["value"]}
                    elif op.get("path") == "/priority/name":
                        state.tickets[tid]["priority"] = {"name": op["value"]}
            return httpx.Response(200, json=state.tickets.get(tid, {}))

        if request.method == "POST" and path.endswith("/notes") and "/service/tickets/" in path:
            tid = path.split("/service/tickets/")[1].split("/")[0]
            note = {"id": len(state.notes) + 1, "ticketId": tid, **(body or {})}
            state.notes.append(note)
            return httpx.Response(201, json=note)

        return httpx.Response(404, json={"message": f"Unhandled CW route: {request.method} {path}"})

    return httpx.MockTransport(handler), state, companion


class ConnectWiseAdapter:
    """Canonical MSPBackendProtocol implementation for ConnectWise Manage REST v3.0."""

    _PRIORITY_MAP = {
        TicketPriority.P1: "Priority 1 - Emergency Response",
        TicketPriority.P2: "Priority 2 - Quick Response",
        TicketPriority.P3: "Priority 3 - Normal Response",
        TicketPriority.P4: "Priority 4 - Scheduled",
    }

    def __init__(
        self,
        base_url: str,
        company_id: str,
        public_key: str,
        private_key: str,
        client_id: str,
        transport: httpx.BaseTransport | None = None,
        rmm_companion: DefaultRMMCompanion | None = None,
    ) -> None:
        token = base64.b64encode(f"{company_id}+{public_key}:{private_key}".encode()).decode("ascii")
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={
                "Authorization": f"Basic {token}",
                "clientId": client_id,
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            transport=transport,
            timeout=20.0,
        )
        self.rmm = rmm_companion or DefaultRMMCompanion(seed_template_id="mac_train_jamf_mdm_expired", ticket_id="201")
        self._approvals: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_env(cls, mock: bool = False) -> ConnectWiseAdapter:
        if mock:
            transport, _, companion = build_connectwise_mock_transport(ticket_id="201")
            return cls(
                base_url="https://mock.connectwise.local",
                company_id="openmsp",
                public_key="pub",
                private_key="priv",
                client_id="client-001",
                transport=transport,
                rmm_companion=companion,
            )
        return cls(
            base_url=os.environ.get("CW_BASE_URL", "https://api-na.myconnectwise.net/v4_6_release/apis/3.0"),
            company_id=os.environ.get("CW_COMPANY_ID", ""),
            public_key=os.environ.get("CW_PUBLIC_KEY", ""),
            private_key=os.environ.get("CW_PRIVATE_KEY", ""),
            client_id=os.environ.get("CW_CLIENT_ID", ""),
        )

    def get_ticket(self, ticket_id: str) -> dict[str, Any]:
        resp = self.client.get(f"/service/tickets/{ticket_id}")
        if resp.status_code != 200:
            return {"ok": False, "error": f"ConnectWise GET ticket failed ({resp.status_code})"}
        data = resp.json()
        cf = {c.get("caption"): c.get("value") for c in data.get("customFields", [])}
        return {
            "ok": True,
            "ticket_id": str(data.get("id", ticket_id)),
            "subject": data.get("summary", ""),
            "description": data.get("initialDescription", ""),
            "requester_user_id": cf.get("UserId", self.rmm.user_id),
            "device_id": cf.get("DeviceId", self.rmm.device_id),
            "status": data.get("status", {}).get("name", "New").lower(),
        }

    def search_tickets(self, query: str, limit: int = 5) -> dict[str, Any]:
        resp = self.client.get("/service/tickets", params={"conditions": f'summary contains "{query}"', "pageSize": limit})
        if resp.status_code != 200:
            return {"ok": False, "error": f"ConnectWise search failed ({resp.status_code})"}
        items = resp.json()
        return {
            "ok": True,
            "count": len(items),
            "tickets": [{"ticket_id": str(i.get("id")), "subject": i.get("summary", "")} for i in items[:limit]],
        }

    def classify_ticket(
        self,
        ticket_id: str,
        category: TicketCategory,
        priority: TicketPriority,
        target_queue: str,
    ) -> dict[str, Any]:
        ops = [
            {"op": "replace", "path": "/priority/name", "value": self._PRIORITY_MAP[priority]},
            {"op": "replace", "path": "/board/name", "value": target_queue},
        ]
        resp = self.client.patch(f"/service/tickets/{ticket_id}", json=ops)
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
        text = f"[{root_cause_code}] {technical_note}" if root_cause_code else technical_note
        resp = self.client.post(
            f"/service/tickets/{ticket_id}/notes",
            json={
                "text": text,
                "internalAnalysisFlag": True,
                "detailDescriptionFlag": False,
                "customerUpdatedFlag": False,
                "externalFlag": False,
            },
        )
        return {"ok": resp.status_code in {200, 201}, "ticket_id": ticket_id, "internalAnalysisFlag": True}

    def reply_customer(
        self,
        ticket_id: str,
        message: str,
        requires_customer_input: bool = False,
    ) -> dict[str, Any]:
        resp = self.client.post(
            f"/service/tickets/{ticket_id}/notes",
            json={
                "text": message,
                "internalAnalysisFlag": False,
                "detailDescriptionFlag": True,
                "customerUpdatedFlag": True,
                "externalFlag": True,
            },
        )
        if requires_customer_input:
            self.client.patch(
                f"/service/tickets/{ticket_id}",
                json=[{"op": "replace", "path": "/status/name", "value": "Waiting Customer"}],
            )
        return {"ok": resp.status_code in {200, 201}, "ticket_id": ticket_id, "detailDescriptionFlag": True}

    def request_approval(
        self,
        ticket_id: str,
        requested_action: RemediationAction,
        justification: str,
    ) -> dict[str, Any]:
        approval_id = f"CW-APR-{ticket_id}-{len(self._approvals) + 1}"
        self._approvals[approval_id] = {
            "ticket_id": ticket_id,
            "requested_action": requested_action.value,
            "granted": False,
        }
        self.add_internal_note(ticket_id, f"Tier-3 Approval ({approval_id}): {justification}", "TIER3_APPROVAL")
        self.client.patch(
            f"/service/tickets/{ticket_id}",
            json=[{"op": "replace", "path": "/status/name", "value": "Waiting Approval"}],
        )
        return {"ok": True, "ticket_id": ticket_id, "approval_id": approval_id, "granted": False}

    def resolve_ticket(self, ticket_id: str, resolution_summary: str) -> dict[str, Any]:
        self.add_internal_note(ticket_id, resolution_summary, "RESOLVED")
        resp = self.client.patch(
            f"/service/tickets/{ticket_id}",
            json=[{"op": "replace", "path": "/status/name", "value": "Completed"}],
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
            f"/service/tickets/{ticket_id}",
            json=[
                {"op": "replace", "path": "/board/name", "value": escalation_queue},
                {"op": "replace", "path": "/status/name", "value": "Escalated"},
            ],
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
