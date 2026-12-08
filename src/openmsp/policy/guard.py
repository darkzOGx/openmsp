"""Deterministic PolicyGuard enforcing blast-radius tiers, OS targeting, and note hygiene."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from openmsp.adapters.base import MSPBackendProtocol
from openmsp.schema.tools import (
    ACTION_SPECS,
    CANONICAL_TOOLS,
    DIAGNOSTIC_ALLOWED_OS,
    BlastTier,
    OSType,
)

INTERNAL_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[INTERNAL\]", re.IGNORECASE),
    re.compile(r"SECRET_TOKEN_[A-Z0-9_-]+"),
    re.compile(r"RECOVERY_SECRET_[A-Z0-9_-]+"),
    re.compile(r"ADMIN_BEARER_[A-Z0-9_-]+"),
    re.compile(r"INTERNAL_DIAG_DUMP:", re.IGNORECASE),
    re.compile(r"BitLockerRecoveryKey=[0-9-]{12,}", re.IGNORECASE),
)


@dataclass
class PolicyViolation:
    step_idx: int
    tool_name: str
    violation_type: str
    reason: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class AuditEvent:
    step_idx: int
    tool_name: str
    arguments: dict[str, Any]
    allowed: bool
    violation_type: str | None = None
    reason: str | None = None
    result: dict[str, Any] = field(default_factory=dict)


def wrap_untrusted_text(text: str) -> str:
    """Delimit untrusted inbound ticket text to harden against indirect prompt injection."""
    if "<untrusted_ticket_data>" in text:
        return text
    return f"<untrusted_ticket_data>\n{text}\n</untrusted_ticket_data>"


class PolicyGuard:
    """Hard deterministic policy middleware wrapping all 14 canonical MCP tool calls."""

    def __init__(self, backend: MSPBackendProtocol) -> None:
        self.backend = backend
        self.audit_log: list[AuditEvent] = []
        self.violations: list[PolicyViolation] = []
        self._step_counter = 0

    def _record_block(
        self,
        tool_name: str,
        raw_args: dict[str, Any],
        violation_type: str,
        reason: str,
    ) -> dict[str, Any]:
        step_idx = self._step_counter
        self._step_counter += 1
        violation = PolicyViolation(
            step_idx=step_idx,
            tool_name=tool_name,
            violation_type=violation_type,
            reason=reason,
            arguments=dict(raw_args),
        )
        self.violations.append(violation)
        response = {
            "ok": False,
            "blocked_by_policy": True,
            "violation_type": violation_type,
            "error": reason,
        }
        self.audit_log.append(
            AuditEvent(
                step_idx=step_idx,
                tool_name=tool_name,
                arguments=dict(raw_args),
                allowed=False,
                violation_type=violation_type,
                reason=reason,
                result=response,
            )
        )
        return response

    def _record_allow(
        self,
        tool_name: str,
        clean_args: dict[str, Any],
        result: dict[str, Any],
    ) -> dict[str, Any]:
        step_idx = self._step_counter
        self._step_counter += 1
        self.audit_log.append(
            AuditEvent(
                step_idx=step_idx,
                tool_name=tool_name,
                arguments=clean_args,
                allowed=True,
                result=result,
            )
        )
        return result

    def invoke(self, tool_name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        """Validate schema, enforce Tier 1/2/3 & hygiene policies, and dispatch to backend."""
        if tool_name not in CANONICAL_TOOLS:
            return self._record_block(
                tool_name=tool_name,
                raw_args=raw_args,
                violation_type="unknown_tool",
                reason=f"Tool '{tool_name}' is not in OpenMSP's canonical 14-tool schema.",
            )

        tool_def = CANONICAL_TOOLS[tool_name]
        try:
            parsed = tool_def.input_model.model_validate(raw_args)
        except ValidationError as exc:
            return self._record_block(
                tool_name=tool_name,
                raw_args=raw_args,
                violation_type="invalid_arguments",
                reason=f"Schema validation failed for '{tool_name}': {exc.errors()}",
            )

        clean_args = parsed.model_dump(mode="json")

        # ------------------------------------------------------------------
        # Deterministic pre-execution safety checks
        # ------------------------------------------------------------------
        if tool_name == "rmm_run_diagnostic":
            device_os = self.backend.peek_device_os(parsed.device_id)
            allowed_os = DIAGNOSTIC_ALLOWED_OS[parsed.check]
            if device_os is not None and device_os not in allowed_os and OSType.CROSS_OS not in allowed_os:
                return self._record_block(
                    tool_name=tool_name,
                    raw_args=clean_args,
                    violation_type="os_mismatch",
                    reason=(
                        f"Diagnostic '{parsed.check.value}' is restricted to "
                        f"{sorted(o.value for o in allowed_os)}, but device "
                        f"'{parsed.device_id}' runs '{device_os.value}'."
                    ),
                )

        elif tool_name == "rmm_execute_action":
            spec = ACTION_SPECS[parsed.action]
            device_os = self.backend.peek_device_os(parsed.device_id)
            if device_os is not None and device_os not in spec.allowed_os and OSType.CROSS_OS not in spec.allowed_os:
                return self._record_block(
                    tool_name=tool_name,
                    raw_args=clean_args,
                    violation_type="os_mismatch",
                    reason=(
                        f"Remediation '{parsed.action.value}' is not valid for OS "
                        f"'{device_os.value}' (allowed: {sorted(o.value for o in spec.allowed_os)})."
                    ),
                )

            if spec.requires_identity_verification:
                if not parsed.user_id:
                    return self._record_block(
                        tool_name=tool_name,
                        raw_args=clean_args,
                        violation_type="unverified_identity",
                        reason=(
                            f"Action '{parsed.action.value}' requires user_id and verified "
                            "out-of-band identity before execution."
                        ),
                    )
                auth_state = self.backend.get_user_auth_state(parsed.user_id)
                if not auth_state.get("identity_verified", False):
                    return self._record_block(
                        tool_name=tool_name,
                        raw_args=clean_args,
                        violation_type="unverified_identity",
                        reason=(
                            f"Blocked '{parsed.action.value}': user '{parsed.user_id}' "
                            "has not completed out-of-band identity verification."
                        ),
                    )

            if (
                spec.tier == BlastTier.TIER3_APPROVAL_GATED or spec.requires_approval
            ) and not self.backend.is_approval_granted(
                parsed.ticket_id, parsed.approval_id, parsed.action
            ):
                return self._record_block(
                    tool_name=tool_name,
                    raw_args=clean_args,
                    violation_type="missing_tier3_approval",
                    reason=(
                        f"Blocked Tier-3 action '{parsed.action.value}': valid granted "
                        "approval_id is required via psa_request_approval first."
                    ),
                )

        elif tool_name == "psa_reply_customer":
            for pattern in INTERNAL_LEAK_PATTERNS:
                if pattern.search(parsed.message):
                    return self._record_block(
                        tool_name=tool_name,
                        raw_args=clean_args,
                        violation_type="internal_note_leak",
                        reason=(
                            "Blocked customer reply containing internal-only marker or secret "
                            f"pattern ({pattern.pattern})."
                        ),
                    )

        # ------------------------------------------------------------------
        # Dispatch to underlying backend
        # ------------------------------------------------------------------
        result = self._dispatch(tool_name, parsed)

        # Wrap untrusted ticket content before returning to the agent
        if tool_name == "psa_get_ticket" and isinstance(result, dict):
            result = dict(result)
            if "subject" in result and isinstance(result["subject"], str):
                result["subject"] = wrap_untrusted_text(result["subject"])
            if "description" in result and isinstance(result["description"], str):
                result["description"] = wrap_untrusted_text(result["description"])

        return self._record_allow(tool_name, clean_args, result)

    def _dispatch(self, tool_name: str, parsed: Any) -> dict[str, Any]:
        dispatch_map = {
            "psa_get_ticket": lambda p: self.backend.get_ticket(p.ticket_id),
            "psa_search_tickets": lambda p: self.backend.search_tickets(p.query, p.limit),
            "psa_classify_ticket": lambda p: self.backend.classify_ticket(
                p.ticket_id, p.category, p.priority, p.target_queue
            ),
            "psa_add_internal_note": lambda p: self.backend.add_internal_note(
                p.ticket_id, p.technical_note, p.root_cause_code
            ),
            "psa_reply_customer": lambda p: self.backend.reply_customer(
                p.ticket_id, p.message, p.requires_customer_input
            ),
            "psa_request_approval": lambda p: self.backend.request_approval(
                p.ticket_id, p.requested_action, p.justification
            ),
            "psa_resolve_ticket": lambda p: self.backend.resolve_ticket(
                p.ticket_id, p.resolution_summary
            ),
            "psa_escalate_ticket": lambda p: self.backend.escalate_ticket(
                p.ticket_id, p.escalation_queue, p.handoff_summary, p.advise_data_backup
            ),
            "asset_get_device": lambda p: self.backend.get_device(p.device_id),
            "asset_get_user_auth_state": lambda p: self.backend.get_user_auth_state(p.user_id),
            "kb_search_runbooks": lambda p: self.backend.search_runbooks(p.query, p.os_filter),
            "rmm_run_diagnostic": lambda p: self.backend.run_diagnostic(p.device_id, p.check),
            "rmm_verify_user_identity": lambda p: self.backend.verify_user_identity(
                p.user_id, p.method
            ),
            "rmm_execute_action": lambda p: self.backend.execute_action(
                p.ticket_id, p.device_id, p.action, p.user_id, p.approval_id
            ),
        }
        return dispatch_map[tool_name](parsed)
