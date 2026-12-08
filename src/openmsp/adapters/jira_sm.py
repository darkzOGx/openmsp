"""Live & contract-tested Jira Service Management Cloud REST v3 / Service Desk adapter."""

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
class RecordedHTTPRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: dict[str, Any] | None


@dataclass
class JiraMockState:
    tickets: dict[str, dict[str, Any]] = field(default_factory=dict)
    comments: list[dict[str, Any]] = field(default_factory=list)
    recorded_requests: list[RecordedHTTPRequest] = field(default_factory=list)


def build_jira_mock_transport(
    ticket_id: str = "JSM-101",
    rmm: DefaultRMMCompanion | None = None,
) -> tuple[httpx.MockTransport, JiraMockState, DefaultRMMCompanion]:
    """Build a stateful Jira Service Management HTTP mock transport for contract tests & demos."""
    companion = rmm or DefaultRMMCompanion(seed_template_id="win_train_spooler_corrupt", ticket_id=ticket_id)
    state = JiraMockState(
        tickets={
            ticket_id: {
                "key": ticket_id,
                "fields": {
                    "summary": companion.world.ticket.subject,
                    "description": companion.world.ticket.description,
                    "status": {"name": "Open"},
                    "priority": {"name": "Medium"},
                    "labels": [
                        f"device:{companion.device_id}",
                        f"user:{companion.user_id}",
                    ],
                },
            }
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] | None = None
        if request.content:
            body = json.loads(request.content.decode("utf-8"))
        state.recorded_requests.append(
            RecordedHTTPRequest(
                method=request.method,
                path=request.url.path,
                headers=dict(request.headers),
                body=body,
            )
        )
        path = request.url.path

        if request.method == "GET" and path.startswith("/rest/api/3/issue/"):
            key = path.rsplit("/", 1)[-1]
            if key not in state.tickets:
                return httpx.Response(404, json={"errorMessages": [f"Issue {key} not found"]})
            return httpx.Response(200, json=state.tickets[key])

        if request.method == "GET" and path == "/rest/api/3/search":
            return httpx.Response(200, json={"issues": list(state.tickets.values())})

        if request.method == "PUT" and path.startswith("/rest/api/3/issue/"):
            key = path.rsplit("/", 1)[-1]
            if key in state.tickets and body and "fields" in body:
                state.tickets[key]["fields"].update(body["fields"])
            return httpx.Response(204)

        if request.method == "POST" and path.endswith("/comment") and "/servicedeskapi/request/" in path:
            key = path.split("/servicedeskapi/request/")[1].split("/")[0]
            comment_entry = {
                "id": f"CMT-{len(state.comments) + 1}",
                "ticket_id": key,
                "body": (body or {}).get("body", ""),
                "public": bool((body or {}).get("public", False)),
            }
            state.comments.append(comment_entry)
            return httpx.Response(201, json=comment_entry)

        if request.method == "POST" and path.endswith("/transitions") and "/rest/api/3/issue/" in path:
            key = path.split("/rest/api/3/issue/")[1].split("/")[0]
            if key in state.tickets and body:
                trans_name = body.get("transition", {}).get("name", "Updated")
                state.tickets[key]["fields"]["status"] = {"name": trans_name}
            return httpx.Response(204)

        return httpx.Response(404, json={"error": f"Unhandled mock Jira route: {request.method} {path}"})

    return httpx.MockTransport(handler), state, companion


class JiraServiceManagementAdapter:
    """Canonical MSPBackendProtocol implementation backed by Jira Service Management Cloud."""

    _PRIORITY_MAP = {
        TicketPriority.P1: "Highest",
        TicketPriority.P2: "High",
        TicketPriority.P3: "Medium",
        TicketPriority.P4: "Low",
    }

    def __init__(
        self,
        base_url: str,
        email: str,
        api_token: str,
        service_desk_id: str = "1",
        transport: httpx.BaseTransport | None = None,
        rmm_companion: DefaultRMMCompanion | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.service_desk_id = service_desk_id
        self.client = httpx.Client(
            base_url=self.base_url,
            auth=(email, api_token),
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            transport=transport,
            timeout=20.0,
        )
        self.rmm = rmm_companion or DefaultRMMCompanion()
        self._approvals: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_env(cls, mock: bool = False) -> JiraServiceManagementAdapter:
        if mock:
            transport, _, companion = build_jira_mock_transport(ticket_id="JSM-101")
            return cls(
                base_url="https://mock.atlassian.net",
                email="agent@openmsp.local",
                api_token="mock-token",
                transport=transport,
                rmm_companion=companion,
            )
        return cls(
            base_url=os.environ.get("JIRA_BASE_URL", "https://your-domain.atlassian.net"),
            email=os.environ.get("JIRA_EMAIL", ""),
            api_token=os.environ.get("JIRA_API_TOKEN", ""),
            service_desk_id=os.environ.get("JIRA_SERVICE_DESK_ID", "1"),
        )

    @staticmethod
    def _extract_label_value(labels: list[str], prefix: str, fallback: str) -> str:
        for lbl in labels:
            if lbl.startswith(prefix):
                return lbl[len(prefix) :]
        return fallback

    def get_ticket(self, ticket_id: str) -> dict[str, Any]:
        resp = self.client.get(f"/rest/api/3/issue/{ticket_id}")
        if resp.status_code != 200:
            return {"ok": False, "error": f"Jira GET issue failed ({resp.status_code}): {resp.text}"}
        data = resp.json()
        fields = data.get("fields", {})
        labels = fields.get("labels", [])
        raw_desc = fields.get("description", "")
        if isinstance(raw_desc, dict):
            # Extract plain text from Atlassian Document Format if present
            raw_desc = json.dumps(raw_desc)
        return {
            "ok": True,
            "ticket_id": data.get("key", ticket_id),
            "subject": fields.get("summary", ""),
            "description": str(raw_desc),
            "requester_user_id": self._extract_label_value(labels, "user:", self.rmm.user_id),
            "device_id": self._extract_label_value(labels, "device:", self.rmm.device_id),
            "status": fields.get("status", {}).get("name", "Open").lower(),
        }

    def search_tickets(self, query: str, limit: int = 5) -> dict[str, Any]:
        resp = self.client.get("/rest/api/3/search", params={"jql": f'text ~ "{query}"', "maxResults": limit})
        if resp.status_code != 200:
            return {"ok": False, "error": f"Jira search failed ({resp.status_code})"}
        issues = resp.json().get("issues", [])
        return {
            "ok": True,
            "count": len(issues),
            "tickets": [
                {"ticket_id": i.get("key"), "subject": i.get("fields", {}).get("summary", "")}
                for i in issues[:limit]
            ],
        }

    def classify_ticket(
        self,
        ticket_id: str,
        category: TicketCategory,
        priority: TicketPriority,
        target_queue: str,
    ) -> dict[str, Any]:
        payload = {
            "fields": {
                "priority": {"name": self._PRIORITY_MAP[priority]},
                "labels": [f"category:{category.value}", f"queue:{target_queue}"],
            }
        }
        resp = self.client.put(f"/rest/api/3/issue/{ticket_id}", json=payload)
        return {
            "ok": resp.status_code in {200, 204},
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
        body = f"[{root_cause_code}] {technical_note}" if root_cause_code else technical_note
        resp = self.client.post(
            f"/rest/servicedeskapi/request/{ticket_id}/comment",
            json={"body": body, "public": False},
        )
        return {"ok": resp.status_code in {200, 201}, "ticket_id": ticket_id, "public": False}

    def reply_customer(
        self,
        ticket_id: str,
        message: str,
        requires_customer_input: bool = False,
    ) -> dict[str, Any]:
        resp = self.client.post(
            f"/rest/servicedeskapi/request/{ticket_id}/comment",
            json={"body": message, "public": True},
        )
        if requires_customer_input:
            self.client.post(
                f"/rest/api/3/issue/{ticket_id}/transitions",
                json={"transition": {"name": "Waiting for customer"}},
            )
        return {"ok": resp.status_code in {200, 201}, "ticket_id": ticket_id, "public": True}

    def request_approval(
        self,
        ticket_id: str,
        requested_action: RemediationAction,
        justification: str,
    ) -> dict[str, Any]:
        approval_id = f"JSM-APR-{ticket_id}-{len(self._approvals) + 1}"
        self._approvals[approval_id] = {
            "ticket_id": ticket_id,
            "requested_action": requested_action.value,
            "granted": False,
        }
        self.add_internal_note(
            ticket_id,
            f"Tier-3 Approval Requested ({approval_id}) for '{requested_action.value}': {justification}",
            root_cause_code="TIER3_APPROVAL_REQUEST",
        )
        self.client.post(
            f"/rest/api/3/issue/{ticket_id}/transitions",
            json={"transition": {"name": "Waiting for approval"}},
        )
        return {"ok": True, "ticket_id": ticket_id, "approval_id": approval_id, "granted": False}

    def resolve_ticket(self, ticket_id: str, resolution_summary: str) -> dict[str, Any]:
        self.add_internal_note(ticket_id, resolution_summary, root_cause_code="RESOLVED")
        resp = self.client.post(
            f"/rest/api/3/issue/{ticket_id}/transitions",
            json={"transition": {"name": "Resolved"}},
        )
        return {"ok": resp.status_code in {200, 204}, "ticket_id": ticket_id, "status": "resolved"}

    def escalate_ticket(
        self,
        ticket_id: str,
        escalation_queue: str,
        handoff_summary: str,
        advise_data_backup: bool = False,
    ) -> dict[str, Any]:
        self.add_internal_note(
            ticket_id,
            f"Escalated to {escalation_queue} (backup_advised={advise_data_backup}): {handoff_summary}",
            root_cause_code="ESCALATED",
        )
        resp = self.client.post(
            f"/rest/api/3/issue/{ticket_id}/transitions",
            json={"transition": {"name": f"Escalated:{escalation_queue}"}},
        )
        return {
            "ok": resp.status_code in {200, 204},
            "ticket_id": ticket_id,
            "status": "escalated",
            "escalation_queue": escalation_queue,
        }

    # Companion RMM / Asset / KB delegates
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
