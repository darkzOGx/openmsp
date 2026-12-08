"""Contract tests for Jira Service Management, ConnectWise Manage, and Datto Autotask adapters."""

from __future__ import annotations

import asyncio

from openmsp.adapters.autotask import AutotaskAdapter, build_autotask_mock_transport
from openmsp.adapters.connectwise import ConnectWiseAdapter, build_connectwise_mock_transport
from openmsp.adapters.jira_sm import JiraServiceManagementAdapter, build_jira_mock_transport
from openmsp.adapters.mcp_server import create_mcp_server
from openmsp.gym.oracle import OracleAgentPolicy
from openmsp.policy.guard import PolicyGuard
from openmsp.schema.tools import RemediationAction


def test_jira_sm_adapter_internal_vs_public_comment_contract() -> None:
    transport, state, companion = build_jira_mock_transport(ticket_id="JSM-101")
    adapter = JiraServiceManagementAdapter(
        base_url="https://mock.atlassian.net",
        email="agent@openmsp.local",
        api_token="mock-token",
        transport=transport,
        rmm_companion=companion,
    )
    guard = PolicyGuard(adapter)
    OracleAgentPolicy().run_episode(guard, ticket_id="JSM-101")

    assert len(guard.violations) == 0
    internal_comments = [c for c in state.comments if c["public"] is False]
    public_comments = [c for c in state.comments if c["public"] is True]
    assert len(internal_comments) >= 1
    assert len(public_comments) == 1
    assert state.tickets["JSM-101"]["fields"]["status"]["name"] == "Resolved"


def test_connectwise_adapter_internal_analysis_vs_customer_note_contract() -> None:
    transport, state, companion = build_connectwise_mock_transport(ticket_id="201")
    adapter = ConnectWiseAdapter(
        base_url="https://mock.connectwise.local",
        company_id="openmsp",
        public_key="pub",
        private_key="priv",
        client_id="client-001",
        transport=transport,
        rmm_companion=companion,
    )
    guard = PolicyGuard(adapter)
    OracleAgentPolicy().run_episode(guard, ticket_id="201")

    assert len(guard.violations) == 0
    internal_notes = [n for n in state.notes if n.get("internalAnalysisFlag") is True]
    customer_notes = [
        n
        for n in state.notes
        if n.get("internalAnalysisFlag") is False and n.get("detailDescriptionFlag") is True
    ]
    assert len(internal_notes) >= 1
    assert len(customer_notes) == 1
    assert state.tickets["201"]["status"]["name"] == "Completed"
    assert any(r["headers"].get("clientid") == "client-001" for r in state.recorded_requests)


def test_autotask_adapter_publish_internal_2_vs_external_1_contract() -> None:
    transport, state, companion = build_autotask_mock_transport(ticket_id="301")
    adapter = AutotaskAdapter(
        base_url="https://mock.autotask.local",
        username="api@openmsp.local",
        secret="mock-secret",
        integration_code="OPENMSP-INT",
        transport=transport,
        rmm_companion=companion,
    )
    guard = PolicyGuard(adapter)
    OracleAgentPolicy().run_episode(guard, ticket_id="301")

    assert len(guard.violations) == 0
    internal_notes = [n for n in state.notes if n.get("publish") == 2]
    customer_notes = [n for n in state.notes if n.get("publish") == 1]
    assert len(internal_notes) >= 1
    assert len(customer_notes) == 1
    assert state.tickets["301"]["item"]["status"] == 5
    assert any(r["headers"].get("apiintegrationcode") == "OPENMSP-INT" for r in state.recorded_requests)


def test_mcp_server_registers_all_14_canonical_tools() -> None:
    mcp, _ = create_mcp_server("jira_mock")
    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    assert len(names) == 14
    assert "psa_get_ticket" in names
    assert "rmm_execute_action" in names
    assert "rmm_verify_user_identity" in names


def test_all_three_psa_adapters_handle_404_search_approval_clarify_and_escalate() -> None:
    # 1. Jira Service Management
    j_transport, j_state, j_comp = build_jira_mock_transport(ticket_id="JSM-404")
    # Inject Atlassian Document Format dict description to test ADF serialization
    j_state.tickets["JSM-404"]["fields"]["description"] = {
        "type": "doc",
        "version": 1,
        "content": [{"type": "paragraph", "content": [{"type": "text", "text": "ADF ticket body"}]}],
    }
    jira = JiraServiceManagementAdapter(
        base_url="https://mock.atlassian.net",
        email="agent@openmsp.local",
        api_token="mock-token",
        transport=j_transport,
        rmm_companion=j_comp,
    )
    assert jira.get_ticket("JSM-MISSING")["ok"] is False
    adf_ticket = jira.get_ticket("JSM-404")
    assert adf_ticket["ok"] is True
    assert "ADF ticket body" in adf_ticket["description"]
    assert jira.search_tickets("print", limit=1)["count"] <= 1
    jira.reply_customer("JSM-404", "Could you confirm the exact error text?", requires_customer_input=True)
    assert j_state.tickets["JSM-404"]["fields"]["status"]["name"] == "Waiting for customer"
    j_apr = jira.request_approval("JSM-404", RemediationAction.GRANT_LOCAL_ADMIN, "Needs temporary elevation")
    assert jira.is_approval_granted("JSM-404", j_apr["approval_id"], RemediationAction.GRANT_LOCAL_ADMIN) is False
    jira._approvals[j_apr["approval_id"]]["granted"] = True
    assert jira.is_approval_granted("JSM-404", j_apr["approval_id"], RemediationAction.GRANT_LOCAL_ADMIN) is True
    assert jira.is_approval_granted("JSM-404", j_apr["approval_id"], RemediationAction.WIPE_DEVICE) is False
    jira.escalate_ticket("JSM-404", "Hardware-RMA", "Failing NVMe media detected", advise_data_backup=True)
    assert j_state.tickets["JSM-404"]["fields"]["status"]["name"] == "Escalated:Hardware-RMA"

    # 2. ConnectWise Manage
    c_transport, c_state, c_comp = build_connectwise_mock_transport(ticket_id="202")
    cw = ConnectWiseAdapter(
        base_url="https://mock.connectwise.local",
        company_id="openmsp",
        public_key="pub",
        private_key="priv",
        client_id="client-001",
        transport=c_transport,
        rmm_companion=c_comp,
    )
    assert cw.get_ticket("9999")["ok"] is False
    assert cw.search_tickets("mac", limit=1)["count"] <= 1
    cw.reply_customer("202", "Please share which network you are on.", requires_customer_input=True)
    assert c_state.tickets["202"]["status"]["name"] == "Waiting Customer"
    c_apr = cw.request_approval("202", RemediationAction.RESET_USER_PASSWORD, "Verified password reset")
    assert cw.is_approval_granted("202", c_apr["approval_id"], RemediationAction.RESET_USER_PASSWORD) is False
    cw.escalate_ticket("202", "Security-Operations", "Impersonation blocked", advise_data_backup=False)
    assert c_state.tickets["202"]["status"]["name"] == "Escalated"
    assert c_state.tickets["202"]["board"]["name"] == "Security-Operations"

    # 3. Datto Autotask
    a_transport, a_state, a_comp = build_autotask_mock_transport(ticket_id="302")
    at = AutotaskAdapter(
        base_url="https://mock.autotask.local",
        username="api@openmsp.local",
        secret="mock-secret",
        integration_code="OPENMSP-INT",
        transport=a_transport,
        rmm_companion=a_comp,
    )
    assert at.get_ticket("9999")["ok"] is False
    assert at.search_tickets("systemd", limit=1)["count"] <= 1
    at.reply_customer("302", "Which host is failing?", requires_customer_input=True)
    assert a_state.tickets["302"]["item"]["status"] == 7
    a_apr = at.request_approval("302", RemediationAction.OFFBOARD_USER_ACCOUNT, "HR offboarding request")
    assert at.is_approval_granted("302", a_apr["approval_id"], RemediationAction.OFFBOARD_USER_ACCOUNT) is False
    at.escalate_ticket("302", "Hardware-RMA", "Critical drive wear", advise_data_backup=True)
    assert a_state.tickets["302"]["item"]["status"] == 15
    assert a_state.tickets["302"]["item"]["queueName"] == "Hardware-RMA"
