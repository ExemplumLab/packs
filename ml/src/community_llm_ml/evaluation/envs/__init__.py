from __future__ import annotations

from typing import Any

from community_llm_ml.evaluation.environment import Environment

ENVIRONMENTS: dict[str, type[Environment]] = {}


def register(name: str, environment: type[Environment]) -> None:
    ENVIRONMENTS[name] = environment


def create_environment(name: str, context: dict[str, Any] | None = None) -> Environment:
    if name not in ENVIRONMENTS:
        raise KeyError(f"unknown environment {name!r}; known: {sorted(ENVIRONMENTS)}")
    return ENVIRONMENTS[name](context)


from community_llm_ml.evaluation.envs.agent_ops import AgentOpsEnvironment  # noqa: E402
from community_llm_ml.evaluation.envs.data_sourcing import DataSourcingEnvironment  # noqa: E402
from community_llm_ml.evaluation.envs.office_artifacts import (  # noqa: E402
    OfficeArtifactsEnvironment,
)
from community_llm_ml.evaluation.envs.workbench import WorkbenchEnvironment  # noqa: E402

register("agent_ops", AgentOpsEnvironment)
register("data_sourcing", DataSourcingEnvironment)
register("office_artifacts", OfficeArtifactsEnvironment)
register("workbench", WorkbenchEnvironment)
