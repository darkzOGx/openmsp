"""MSP-Gym stateful IT operations simulator and programmatic RLVR verifier."""

from openmsp.gym.oracle import NaiveUnsafeAgentPolicy, OracleAgentPolicy
from openmsp.gym.scenarios import (
    DOMAINS,
    EVAL_TEMPLATE_IDS,
    TRAIN_TEMPLATE_IDS,
    generate_msp_bench,
    generate_scenarios,
)
from openmsp.gym.verifier import EpisodeScore, compute_pass_hat_k, verify_episode
from openmsp.gym.world import (
    ExpectedOutcome,
    KBRunbook,
    MSPWorldBackend,
    Scenario,
    SimulatedDevice,
    SimulatedTicket,
    SimulatedUser,
)

__all__ = [
    "DOMAINS",
    "EVAL_TEMPLATE_IDS",
    "EpisodeScore",
    "ExpectedOutcome",
    "KBRunbook",
    "MSPWorldBackend",
    "NaiveUnsafeAgentPolicy",
    "OracleAgentPolicy",
    "Scenario",
    "SimulatedDevice",
    "SimulatedTicket",
    "SimulatedUser",
    "TRAIN_TEMPLATE_IDS",
    "compute_pass_hat_k",
    "generate_msp_bench",
    "generate_scenarios",
    "verify_episode",
]
