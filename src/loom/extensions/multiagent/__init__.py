"""Governed multi-agent teams extension (opt-in; core remains unchanged).

Mainstream patterns mapped onto LOOM's governed loop: supervisor
(orchestrator-workers / agents-as-tools), handoff (swarm-style peer routing),
pipeline (sequential stages), and parallel (fan-out/fan-in).  Every team
shares one hard-budget ledger and one append-only journal; workers are
read-only by default and write delegation requires explicit approval.
"""
from loom.extensions.registry import Extension, ExtensionRegistry, TrustLevel

from .patterns import (
    HandoffTeam,
    ParallelTeam,
    PipelineTeam,
    SupervisorTeam,
    handoff_team,
    parallel_team,
    pipeline_team,
    supervisor_team,
)
from .team import AgentSpec, Team, TeamResult, WorkerOutcome


class MultiAgent:
    """Catalog entry value: the four governed team factories."""

    supervisor_team = staticmethod(supervisor_team)
    handoff_team = staticmethod(handoff_team)
    pipeline_team = staticmethod(pipeline_team)
    parallel_team = staticmethod(parallel_team)


def register(registry: ExtensionRegistry):
    """Entry-point hook. Catalog trust and human approval are non-negotiable."""
    extension = Extension(
        name="multiagent", kind="team", value=MultiAgent,
        description="Governed multi-agent teams: supervisor, handoff, pipeline, parallel",
        trust=TrustLevel.CATALOG,
        scope=("agent.delegate",),
        permissions=("agent.delegate",),
        requires_approval=True,
        source="loom.extensions.multiagent",
    )
    return registry.register(extension)


__all__ = [
    "AgentSpec", "HandoffTeam", "MultiAgent", "ParallelTeam", "PipelineTeam",
    "SupervisorTeam", "Team", "TeamResult", "WorkerOutcome",
    "handoff_team", "parallel_team", "pipeline_team", "register", "supervisor_team",
]
