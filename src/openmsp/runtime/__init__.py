"""Standalone self-hosted autonomous MSP agent runtime."""

from openmsp.runtime.agent_loop import OpenAICompatibleLLMClient, run_ticket_once

__all__ = ["OpenAICompatibleLLMClient", "run_ticket_once"]
