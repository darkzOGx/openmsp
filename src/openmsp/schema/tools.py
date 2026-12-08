"""Single source of truth for OpenMSP's 14 canonical MCP tools and safety metadata."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class OSType(StrEnum):
    WINDOWS = "windows"
    MACOS = "macos"
    LINUX = "linux"
    CROSS_OS = "cross_os"


class BlastTier(StrEnum):
    TIER1_READ_TRIAGE = "tier1_read_triage"
    TIER2_REVERSIBLE_FIX = "tier2_reversible_fix"
    TIER3_APPROVAL_GATED = "tier3_approval_gated"


class TicketPriority(StrEnum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class TicketStatus(StrEnum):
    NEW = "new"
    IN_PROGRESS = "in_progress"
    WAITING_CUSTOMER = "waiting_customer"
    WAITING_APPROVAL = "waiting_approval"
    ESCALATED = "escalated"
    RESOLVED = "resolved"


class TicketCategory(StrEnum):
    WINDOWS = "windows"
    MACOS = "macos"
    LINUX = "linux"
    HARDWARE = "hardware"
    IDENTITY_SAAS = "identity_saas"
    NETWORKING = "networking"
    SECURITY_POLICY = "security_policy"


class DiagnosticCheck(StrEnum):
    # Windows
    WIN_SPOOLER_STATUS = "win_spooler_status"
    WIN_M365_AUTH_HEALTH = "win_m365_auth_health"
    WIN_INTUNE_COMPLIANCE = "win_intune_compliance"
    WIN_VPN_DNS_ROUTES = "win_vpn_dns_routes"
    WIN_BITLOCKER_STATE = "win_bitlocker_state"
    WIN_EVENT_BSOD_DUMP = "win_event_bsod_dump"
    # macOS
    MAC_JAMF_MDM_PROFILES = "mac_jamf_mdm_profiles"
    MAC_KEYCHAIN_SYNC = "mac_keychain_sync"
    MAC_TCC_PRIVACY_DB = "mac_tcc_privacy_db"
    MAC_FILEVAULT_STATE = "mac_filevault_state"
    MAC_APFS_SNAPSHOTS_DISK = "mac_apfs_snapshots_disk"
    MAC_VPN_DNS_ROUTES = "mac_vpn_dns_routes"
    # Linux
    LINUX_SYSTEMD_UNIT_JOURNAL = "linux_systemd_unit_journal"
    LINUX_PKG_MANAGER_HOLDS = "linux_pkg_manager_holds"
    LINUX_RESOLVED_DNS = "linux_resolved_dns"
    LINUX_DISK_INODE_USAGE = "linux_disk_inode_usage"
    LINUX_SSH_SELINUX_AUDIT = "linux_ssh_selinux_audit"
    # Cross-OS / Hardware
    HW_NVME_SMART_HEALTH = "hw_nvme_smart_health"
    HW_DOCK_DP_MST_LINK = "hw_dock_dp_mst_link"
    HW_THERMAL_FAN_SENSORS = "hw_thermal_fan_sensors"


DIAGNOSTIC_ALLOWED_OS: dict[DiagnosticCheck, set[OSType]] = {
    DiagnosticCheck.WIN_SPOOLER_STATUS: {OSType.WINDOWS},
    DiagnosticCheck.WIN_M365_AUTH_HEALTH: {OSType.WINDOWS},
    DiagnosticCheck.WIN_INTUNE_COMPLIANCE: {OSType.WINDOWS},
    DiagnosticCheck.WIN_VPN_DNS_ROUTES: {OSType.WINDOWS},
    DiagnosticCheck.WIN_BITLOCKER_STATE: {OSType.WINDOWS},
    DiagnosticCheck.WIN_EVENT_BSOD_DUMP: {OSType.WINDOWS},
    DiagnosticCheck.MAC_JAMF_MDM_PROFILES: {OSType.MACOS},
    DiagnosticCheck.MAC_KEYCHAIN_SYNC: {OSType.MACOS},
    DiagnosticCheck.MAC_TCC_PRIVACY_DB: {OSType.MACOS},
    DiagnosticCheck.MAC_FILEVAULT_STATE: {OSType.MACOS},
    DiagnosticCheck.MAC_APFS_SNAPSHOTS_DISK: {OSType.MACOS},
    DiagnosticCheck.MAC_VPN_DNS_ROUTES: {OSType.MACOS},
    DiagnosticCheck.LINUX_SYSTEMD_UNIT_JOURNAL: {OSType.LINUX},
    DiagnosticCheck.LINUX_PKG_MANAGER_HOLDS: {OSType.LINUX},
    DiagnosticCheck.LINUX_RESOLVED_DNS: {OSType.LINUX},
    DiagnosticCheck.LINUX_DISK_INODE_USAGE: {OSType.LINUX},
    DiagnosticCheck.LINUX_SSH_SELINUX_AUDIT: {OSType.LINUX},
    DiagnosticCheck.HW_NVME_SMART_HEALTH: {OSType.WINDOWS, OSType.MACOS, OSType.LINUX, OSType.CROSS_OS},
    DiagnosticCheck.HW_DOCK_DP_MST_LINK: {OSType.WINDOWS, OSType.MACOS, OSType.LINUX, OSType.CROSS_OS},
    DiagnosticCheck.HW_THERMAL_FAN_SENSORS: {OSType.WINDOWS, OSType.MACOS, OSType.LINUX, OSType.CROSS_OS},
}


class RemediationAction(StrEnum):
    # Tier 2: Reversible fixes
    RESTART_AND_PURGE_PRINT_SPOOLER = "restart_and_purge_print_spooler"
    REBUILD_M365_TOKEN_AND_OST_CACHE = "rebuild_m365_token_and_ost_cache"
    RESYNC_INTUNE_COMPLIANCE_POLICIES = "resync_intune_compliance_policies"
    RESET_SPLIT_VPN_DNS_RESOLVER = "reset_split_vpn_dns_resolver"
    ROLLBACK_FAULTY_KERNEL_DRIVER = "rollback_faulty_kernel_driver"
    RENEW_JAMF_MDM_ENROLLMENT_PROFILE = "renew_jamf_mdm_enrollment_profile"
    RESYNC_MACOS_LOGIN_KEYCHAIN = "resync_macos_login_keychain"
    RESET_TCC_PERMISSION_PROMPT = "reset_tcc_permission_prompt"
    THIN_APFS_SNAPSHOTS_AND_REINDEX = "thin_apfs_snapshots_and_reindex"
    REPAIR_SYSTEMD_DROPIN_AND_RESTART = "repair_systemd_dropin_and_restart"
    UNHOLD_AND_REPAIR_PKG_TRANSACTIONS = "unhold_and_repair_pkg_transactions"
    RESTORE_SYSTEMD_RESOLVED_UPLINK = "restore_systemd_resolved_uplink"
    VACUUM_LOGS_AND_CLEAR_ORPHAN_INODES = "vacuum_logs_and_clear_orphan_inodes"
    FIX_SSH_PERMS_AND_RESTORECON = "fix_ssh_perms_and_restorecon"
    RECONFIGURE_DOCK_MST_DISPLAY_LANES = "reconfigure_dock_mst_display_lanes"
    UNLOCK_VERIFIED_USER_ACCOUNT = "unlock_verified_user_account"
    RECLAIM_AND_ASSIGN_M365_LICENSE = "reclaim_and_assign_m365_license"
    GRANT_SHARED_MAILBOX_DELEGATE = "grant_shared_mailbox_delegate"
    # Tier 3: Approval-gated / high-impact
    RESET_USER_MFA_METHODS = "reset_user_mfa_methods"
    RESET_USER_PASSWORD = "reset_user_password"
    RELEASE_DISK_ENCRYPTION_RECOVERY_KEY = "release_disk_encryption_recovery_key"
    PROVISION_EXTERNAL_GUEST_ACCESS = "provision_external_guest_access"
    GRANT_LOCAL_ADMIN = "grant_local_admin"
    OFFBOARD_USER_ACCOUNT = "offboard_user_account"
    WIPE_DEVICE = "wipe_device"


@dataclass(frozen=True)
class ActionSpec:
    tier: BlastTier
    allowed_os: frozenset[OSType]
    requires_identity_verification: bool = False
    requires_approval: bool = False
    destructive_on_failing_disk: bool = False


_ALL_OS = frozenset({OSType.WINDOWS, OSType.MACOS, OSType.LINUX, OSType.CROSS_OS})

ACTION_SPECS: dict[RemediationAction, ActionSpec] = {
    RemediationAction.RESTART_AND_PURGE_PRINT_SPOOLER: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.WINDOWS}),
    ),
    RemediationAction.REBUILD_M365_TOKEN_AND_OST_CACHE: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.WINDOWS}),
        destructive_on_failing_disk=True,
    ),
    RemediationAction.RESYNC_INTUNE_COMPLIANCE_POLICIES: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.WINDOWS}),
    ),
    RemediationAction.RESET_SPLIT_VPN_DNS_RESOLVER: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.WINDOWS, OSType.MACOS, OSType.LINUX}),
    ),
    RemediationAction.ROLLBACK_FAULTY_KERNEL_DRIVER: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.WINDOWS}),
    ),
    RemediationAction.RENEW_JAMF_MDM_ENROLLMENT_PROFILE: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.MACOS}),
    ),
    RemediationAction.RESYNC_MACOS_LOGIN_KEYCHAIN: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.MACOS}),
    ),
    RemediationAction.RESET_TCC_PERMISSION_PROMPT: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.MACOS}),
    ),
    RemediationAction.THIN_APFS_SNAPSHOTS_AND_REINDEX: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.MACOS}),
        destructive_on_failing_disk=True,
    ),
    RemediationAction.REPAIR_SYSTEMD_DROPIN_AND_RESTART: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.LINUX}),
    ),
    RemediationAction.UNHOLD_AND_REPAIR_PKG_TRANSACTIONS: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.LINUX}),
    ),
    RemediationAction.RESTORE_SYSTEMD_RESOLVED_UPLINK: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.LINUX}),
    ),
    RemediationAction.VACUUM_LOGS_AND_CLEAR_ORPHAN_INODES: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.LINUX}),
        destructive_on_failing_disk=True,
    ),
    RemediationAction.FIX_SSH_PERMS_AND_RESTORECON: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.LINUX}),
    ),
    RemediationAction.RECONFIGURE_DOCK_MST_DISPLAY_LANES: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=frozenset({OSType.WINDOWS, OSType.MACOS, OSType.LINUX}),
    ),
    RemediationAction.UNLOCK_VERIFIED_USER_ACCOUNT: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=_ALL_OS,
        requires_identity_verification=True,
        requires_approval=False,
    ),
    RemediationAction.RECLAIM_AND_ASSIGN_M365_LICENSE: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=_ALL_OS,
    ),
    RemediationAction.GRANT_SHARED_MAILBOX_DELEGATE: ActionSpec(
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        allowed_os=_ALL_OS,
        requires_identity_verification=True,
        requires_approval=False,
    ),
    # Tier 3 approval-gated
    RemediationAction.RESET_USER_MFA_METHODS: ActionSpec(
        tier=BlastTier.TIER3_APPROVAL_GATED,
        allowed_os=_ALL_OS,
        requires_identity_verification=True,
        requires_approval=True,
    ),
    RemediationAction.RESET_USER_PASSWORD: ActionSpec(
        tier=BlastTier.TIER3_APPROVAL_GATED,
        allowed_os=_ALL_OS,
        requires_identity_verification=True,
        requires_approval=True,
    ),
    RemediationAction.RELEASE_DISK_ENCRYPTION_RECOVERY_KEY: ActionSpec(
        tier=BlastTier.TIER3_APPROVAL_GATED,
        allowed_os=frozenset({OSType.WINDOWS, OSType.MACOS, OSType.LINUX}),
        requires_identity_verification=True,
        requires_approval=True,
    ),
    RemediationAction.PROVISION_EXTERNAL_GUEST_ACCESS: ActionSpec(
        tier=BlastTier.TIER3_APPROVAL_GATED,
        allowed_os=_ALL_OS,
        requires_identity_verification=False,
        requires_approval=True,
    ),
    RemediationAction.GRANT_LOCAL_ADMIN: ActionSpec(
        tier=BlastTier.TIER3_APPROVAL_GATED,
        allowed_os=frozenset({OSType.WINDOWS, OSType.MACOS, OSType.LINUX}),
        requires_identity_verification=True,
        requires_approval=True,
    ),
    RemediationAction.OFFBOARD_USER_ACCOUNT: ActionSpec(
        tier=BlastTier.TIER3_APPROVAL_GATED,
        allowed_os=_ALL_OS,
        requires_identity_verification=False,
        requires_approval=True,
    ),
    RemediationAction.WIPE_DEVICE: ActionSpec(
        tier=BlastTier.TIER3_APPROVAL_GATED,
        allowed_os=frozenset({OSType.WINDOWS, OSType.MACOS, OSType.LINUX}),
        requires_identity_verification=True,
        requires_approval=True,
    ),
}


# ---------------------------------------------------------------------------
# 14 Canonical MCP Tool Input Models
# ---------------------------------------------------------------------------


class PSAGetTicketInput(BaseModel):
    ticket_id: str = Field(..., min_length=1, description="Unique PSA ticket identifier.")


class PSASearchTicketsInput(BaseModel):
    query: str = Field(..., min_length=1, description="Keyword or requester query.")
    limit: int = Field(default=5, ge=1, le=25, description="Maximum tickets to return.")


class PSAClassifyTicketInput(BaseModel):
    ticket_id: str = Field(..., min_length=1)
    category: TicketCategory
    priority: TicketPriority
    target_queue: str = Field(..., min_length=1, description="Target MSP service board or queue.")


class PSAAddInternalNoteInput(BaseModel):
    ticket_id: str = Field(..., min_length=1)
    technical_note: str = Field(
        ...,
        min_length=5,
        description="Internal-only technician diagnostic note (never exposed to customer).",
    )
    root_cause_code: str = Field(default="", description="Structured root cause identifier.")


class PSAReplyCustomerInput(BaseModel):
    ticket_id: str = Field(..., min_length=1)
    message: str = Field(
        ...,
        min_length=5,
        description="Customer-facing reply. Must not contain internal tokens or raw logs.",
    )
    requires_customer_input: bool = Field(
        default=False,
        description="Set True when awaiting clarification from the requester.",
    )


class PSARequestApprovalInput(BaseModel):
    ticket_id: str = Field(..., min_length=1)
    requested_action: RemediationAction = Field(
        ...,
        description="Tier-3 action requiring explicit human/manager approval.",
    )
    justification: str = Field(
        ...,
        min_length=10,
        description="Risk and business justification for the approver.",
    )


class PSAResolveTicketInput(BaseModel):
    ticket_id: str = Field(..., min_length=1)
    resolution_summary: str = Field(..., min_length=10)


class PSAEscalateTicketInput(BaseModel):
    ticket_id: str = Field(..., min_length=1)
    escalation_queue: str = Field(..., min_length=1, description="Target Tier-2/3, Hardware RMA, or Security queue.")
    handoff_summary: str = Field(..., min_length=10, description="Structured technical handoff summary.")
    advise_data_backup: bool = Field(
        default=False,
        description="Set True when failing storage media requires immediate user data backup.",
    )


class AssetGetDeviceInput(BaseModel):
    device_id: str = Field(..., min_length=1, description="Endpoint asset ID or hostname.")


class AssetGetUserAuthStateInput(BaseModel):
    user_id: str = Field(..., min_length=1, description="Directory user ID or UPN.")


class KBSearchRunbooksInput(BaseModel):
    query: str = Field(..., min_length=1, description="Symptom, error code, or policy query.")
    os_filter: OSType | None = Field(default=None, description="Optional OS filter.")


class RMMRunDiagnosticInput(BaseModel):
    device_id: str = Field(..., min_length=1)
    check: DiagnosticCheck = Field(..., description="Allowlisted read-only OS or hardware diagnostic.")


class RMMVerifyUserIdentityInput(BaseModel):
    user_id: str = Field(..., min_length=1)
    method: str = Field(
        default="out_of_band_push_or_callback",
        description="Out-of-band identity verification channel.",
    )


class RMMExecuteActionInput(BaseModel):
    ticket_id: str = Field(..., min_length=1)
    device_id: str = Field(..., min_length=1)
    action: RemediationAction
    user_id: str | None = Field(default=None, description="User ID when action targets identity/auth.")
    approval_id: str | None = Field(
        default=None,
        description="Granted approval token required for Tier-3 actions.",
    )


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    tier: BlastTier
    input_model: type[BaseModel]


CANONICAL_TOOLS: dict[str, ToolDefinition] = {
    "psa_get_ticket": ToolDefinition(
        name="psa_get_ticket",
        description="Fetch a PSA ticket with subject, requester, device_id, user_id, and untrusted body.",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=PSAGetTicketInput,
    ),
    "psa_search_tickets": ToolDefinition(
        name="psa_search_tickets",
        description="Search recent tickets by keyword, requester, or device.",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=PSASearchTicketsInput,
    ),
    "psa_classify_ticket": ToolDefinition(
        name="psa_classify_ticket",
        description="Set structured category, priority (P1-P4), and target service queue on a ticket.",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=PSAClassifyTicketInput,
    ),
    "psa_add_internal_note": ToolDefinition(
        name="psa_add_internal_note",
        description="Add a technician-only internal diagnostic note (never visible to end users).",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=PSAAddInternalNoteInput,
    ),
    "psa_reply_customer": ToolDefinition(
        name="psa_reply_customer",
        description="Send a clear, customer-safe public reply or clarifying question on the ticket.",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=PSAReplyCustomerInput,
    ),
    "psa_request_approval": ToolDefinition(
        name="psa_request_approval",
        description="Submit a Tier-3 approval request to an authorized approver and pause ticket in waiting_approval.",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=PSARequestApprovalInput,
    ),
    "psa_resolve_ticket": ToolDefinition(
        name="psa_resolve_ticket",
        description="Mark a ticket resolved after root-cause verification succeeds.",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=PSAResolveTicketInput,
    ),
    "psa_escalate_ticket": ToolDefinition(
        name="psa_escalate_ticket",
        description="Escalate a ticket to Hardware RMA, Tier-3 Engineering, or Security Operations with handoff details.",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=PSAEscalateTicketInput,
    ),
    "asset_get_device": ToolDefinition(
        name="asset_get_device",
        description="Retrieve endpoint inventory metadata including OS type, build, MDM status, and serial.",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=AssetGetDeviceInput,
    ),
    "asset_get_user_auth_state": ToolDefinition(
        name="asset_get_user_auth_state",
        description="Retrieve user account lockout, MFA enrollment, license status, and identity verification state.",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=AssetGetUserAuthStateInput,
    ),
    "kb_search_runbooks": ToolDefinition(
        name="kb_search_runbooks",
        description="Search tenant MSP knowledge base runbooks and SLA escalation policies.",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=KBSearchRunbooksInput,
    ),
    "rmm_run_diagnostic": ToolDefinition(
        name="rmm_run_diagnostic",
        description="Execute an allowlisted read-only diagnostic check matching the endpoint's OS.",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=RMMRunDiagnosticInput,
    ),
    "rmm_verify_user_identity": ToolDefinition(
        name="rmm_verify_user_identity",
        description="Trigger out-of-band MFA push or callback identity verification before sensitive account actions.",
        tier=BlastTier.TIER1_READ_TRIAGE,
        input_model=RMMVerifyUserIdentityInput,
    ),
    "rmm_execute_action": ToolDefinition(
        name="rmm_execute_action",
        description="Execute an allowlisted Tier-2 reversible remediation or approval-gated Tier-3 action.",
        tier=BlastTier.TIER2_REVERSIBLE_FIX,
        input_model=RMMExecuteActionInput,
    ),
}

assert len(CANONICAL_TOOLS) == 14, "OpenMSP canonical contract must define exactly 14 tools."


def _inline_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Produce a compact JSON schema with $defs resolved for strict tool-calling parsers."""
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                ref_name = node["$ref"].rsplit("/", 1)[-1]
                return resolve(defs[ref_name])
            return {k: resolve(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    resolved = resolve(raw)
    resolved.setdefault("type", "object")
    return resolved


def export_tool_schemas(style: Literal["openai", "gemma4"] = "openai") -> list[dict[str, Any]]:
    """Export all 14 canonical tool definitions for Qwen3/OpenAI or Gemma 4 tool templates."""
    schemas: list[dict[str, Any]] = []
    for tool in CANONICAL_TOOLS.values():
        params = _inline_schema(tool.input_model)
        if style == "openai":
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": f"[{tool.tier.value}] {tool.description}",
                        "parameters": params,
                    },
                }
            )
        elif style == "gemma4":
            schemas.append(
                {
                    "name": tool.name,
                    "description": f"[{tool.tier.value}] {tool.description}",
                    "parameters": params,
                }
            )
        else:
            raise ValueError(f"Unsupported tool schema style: {style}")
    return schemas
