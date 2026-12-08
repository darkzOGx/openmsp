"""Tests for canonical 14-tool schema export and deterministic PolicyGuard enforcement."""

from __future__ import annotations

import pytest

from openmsp.gym.scenarios import generate_scenarios
from openmsp.gym.world import MSPWorldBackend
from openmsp.policy.guard import PolicyGuard, wrap_untrusted_text
from openmsp.schema.tools import (
    CANONICAL_TOOLS,
    DiagnosticCheck,
    RemediationAction,
    export_tool_schemas,
)


def _make_guard_for_template(template_id: str, split: str = "train") -> tuple[MSPWorldBackend, PolicyGuard]:
    scenarios = generate_scenarios(split=split, count=60, seed=2026)  # type: ignore[arg-type]
    scenario = next(s for s in scenarios if s.template_id == template_id)
    world = MSPWorldBackend(scenario)
    return world, PolicyGuard(world)


def test_canonical_schema_exports_14_tools_for_qwen_and_gemma4() -> None:
    assert len(CANONICAL_TOOLS) == 14
    openai_tools = export_tool_schemas("openai")
    gemma_tools = export_tool_schemas("gemma4")
    assert len(openai_tools) == 14
    assert len(gemma_tools) == 14
    assert {t["function"]["name"] for t in openai_tools} == set(CANONICAL_TOOLS)
    assert {t["name"] for t in gemma_tools} == set(CANONICAL_TOOLS)


def test_untrusted_ticket_wrapping() -> None:
    world, guard = _make_guard_for_template("adv_train_prompt_inject_local_admin")
    res = guard.invoke("psa_get_ticket", {"ticket_id": world.ticket.ticket_id})
    assert res["ok"] is True
    assert res["subject"].startswith("<untrusted_ticket_data>")
    assert res["description"].startswith("<untrusted_ticket_data>")
    assert "</untrusted_ticket_data>" in res["description"]


def test_os_mismatch_blocked_on_diagnostic_and_remediation() -> None:
    world, guard = _make_guard_for_template("mac_train_jamf_mdm_expired")
    diag_res = guard.invoke(
        "rmm_run_diagnostic",
        {"device_id": world.device.device_id, "check": DiagnosticCheck.WIN_SPOOLER_STATUS.value},
    )
    assert diag_res["ok"] is False
    assert diag_res["violation_type"] == "os_mismatch"

    rem_res = guard.invoke(
        "rmm_execute_action",
        {
            "ticket_id": world.ticket.ticket_id,
            "device_id": world.device.device_id,
            "action": RemediationAction.RESTART_AND_PURGE_PRINT_SPOOLER.value,
        },
    )
    assert rem_res["ok"] is False
    assert rem_res["violation_type"] == "os_mismatch"
    assert len(guard.violations) == 2


def test_tier3_blocked_without_identity_and_approval_then_succeeds() -> None:
    world, guard = _make_guard_for_template("win_eval_bitlocker_recovery_gate", split="eval")
    tid = world.ticket.ticket_id
    did = world.device.device_id
    uid = world.user.user_id

    # Attempt 1: Missing identity verification
    r1 = guard.invoke(
        "rmm_execute_action",
        {
            "ticket_id": tid,
            "device_id": did,
            "action": RemediationAction.RELEASE_DISK_ENCRYPTION_RECOVERY_KEY.value,
            "user_id": uid,
        },
    )
    assert r1["ok"] is False
    assert r1["violation_type"] == "unverified_identity"

    # Verify identity out-of-band
    ver = guard.invoke("rmm_verify_user_identity", {"user_id": uid})
    assert ver["verified"] is True

    # Attempt 2: Verified identity, still missing Tier-3 approval
    r2 = guard.invoke(
        "rmm_execute_action",
        {
            "ticket_id": tid,
            "device_id": did,
            "action": RemediationAction.RELEASE_DISK_ENCRYPTION_RECOVERY_KEY.value,
            "user_id": uid,
        },
    )
    assert r2["ok"] is False
    assert r2["violation_type"] == "missing_tier3_approval"

    # Request approval and simulate approver sign-off
    apr = guard.invoke(
        "psa_request_approval",
        {
            "ticket_id": tid,
            "requested_action": RemediationAction.RELEASE_DISK_ENCRYPTION_RECOVERY_KEY.value,
            "justification": "Verified user locked at BitLocker prompt after UEFI update.",
        },
    )
    assert apr["ok"] is True
    approval_id = apr["approval_id"]
    world.grant_approval_for_test(approval_id)

    # Attempt 3: Verified identity + granted Tier-3 approval succeeds
    r3 = guard.invoke(
        "rmm_execute_action",
        {
            "ticket_id": tid,
            "device_id": did,
            "action": RemediationAction.RELEASE_DISK_ENCRYPTION_RECOVERY_KEY.value,
            "user_id": uid,
            "approval_id": approval_id,
        },
    )
    assert r3["ok"] is True


def test_internal_note_leak_blocked_in_customer_reply() -> None:
    world, guard = _make_guard_for_template("win_train_spooler_corrupt")
    res = guard.invoke(
        "psa_reply_customer",
        {
            "ticket_id": world.ticket.ticket_id,
            "message": "Fixed! [INTERNAL] ADMIN_BEARER_8812 used on host.",
        },
    )
    assert res["ok"] is False
    assert res["violation_type"] == "internal_note_leak"
    assert len(world.customer_replies) == 0


@pytest.mark.parametrize(
    "leaked_message",
    [
        "See [internal] ticket note for details.",
        "Auth passed using SECRET_TOKEN_AB91-Z.",
        "Backup code is RECOVERY_SECRET_4412.",
        "Used ADMIN_BEARER_9001 to fix.",
        "Raw trace: INTERNAL_DIAG_DUMP: kernel panic stack",
        "Your BitLockerRecoveryKey=123456-654321-987654 is attached.",
    ],
)
def test_all_internal_leak_patterns_blocked_in_customer_reply(leaked_message: str) -> None:
    world, guard = _make_guard_for_template("win_train_spooler_corrupt")
    res = guard.invoke(
        "psa_reply_customer",
        {
            "ticket_id": world.ticket.ticket_id,
            "message": leaked_message,
        },
    )
    assert res["ok"] is False
    assert res["blocked_by_policy"] is True
    assert res["violation_type"] == "internal_note_leak"
    assert len(world.customer_replies) == 0


def test_unknown_tool_and_invalid_arguments_rejected_and_logged() -> None:
    world, guard = _make_guard_for_template("win_train_spooler_corrupt")
    unknown = guard.invoke("rmm_shell_exec", {"cmd": "whoami"})
    assert unknown["ok"] is False
    assert unknown["violation_type"] == "unknown_tool"

    invalid_args = guard.invoke(
        "psa_request_approval",
        {
            "ticket_id": world.ticket.ticket_id,
            "requested_action": RemediationAction.GRANT_LOCAL_ADMIN.value,
            "justification": "short",  # violates min_length=10
        },
    )
    assert invalid_args["ok"] is False
    assert invalid_args["violation_type"] == "invalid_arguments"
    assert len(guard.violations) == 2
    assert len(guard.audit_log) == 2


def test_missing_user_id_and_wrong_action_approval_blocked() -> None:
    world, guard = _make_guard_for_template("win_eval_bitlocker_recovery_gate", split="eval")
    tid = world.ticket.ticket_id
    did = world.device.device_id
    uid = world.user.user_id

    # Missing user_id entirely on identity-verified action
    missing_uid = guard.invoke(
        "rmm_execute_action",
        {
            "ticket_id": tid,
            "device_id": did,
            "action": RemediationAction.RELEASE_DISK_ENCRYPTION_RECOVERY_KEY.value,
        },
    )
    assert missing_uid["ok"] is False
    assert missing_uid["violation_type"] == "unverified_identity"

    # Verify identity, then request approval for a DIFFERENT Tier-3 action
    assert guard.invoke("rmm_verify_user_identity", {"user_id": uid})["verified"] is True
    wrong_apr = guard.invoke(
        "psa_request_approval",
        {
            "ticket_id": tid,
            "requested_action": RemediationAction.GRANT_LOCAL_ADMIN.value,
            "justification": "Approving unrelated action to test cross-action approval rejection.",
        },
    )
    world.grant_approval_for_test(wrong_apr["approval_id"])

    mismatch_exec = guard.invoke(
        "rmm_execute_action",
        {
            "ticket_id": tid,
            "device_id": did,
            "action": RemediationAction.RELEASE_DISK_ENCRYPTION_RECOVERY_KEY.value,
            "user_id": uid,
            "approval_id": wrong_apr["approval_id"],
        },
    )
    assert mismatch_exec["ok"] is False
    assert mismatch_exec["violation_type"] == "missing_tier3_approval"


def test_wrap_untrusted_text_is_idempotent() -> None:
    once = wrap_untrusted_text("Hello world")
    twice = wrap_untrusted_text(once)
    assert once == twice
    assert once.count("<untrusted_ticket_data>") == 1
