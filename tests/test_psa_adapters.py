"""Contract tests for Jira Service Management, ConnectWise Manage, and Datto Autotask adapters."""

from __future__ import annotations

import asyncio

from openmsp.adapters.autotask import AutotaskAdapter, build_autotask_mock_transport
from openmsp.adapters.connectwise import ConnectWiseAdapter, build_connectwise_mock_transport
from openmsp.adapters.jira_sm import JiraServiceManagementAdapter, build_jira_mock_transport
from openmsp.adapters.mcp_server import create_mcp_server
from openmsp.gym.oracle import OracleAgentPolicy
from openmsp.policy.guard import PolicyGuard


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
