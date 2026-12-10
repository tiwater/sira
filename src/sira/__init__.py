"""SIRA: Verifier-Guided Code-as-Policies Evolution & Online 0-CodeGen Governance.

Exports the Canonical Six-Primitive & Tri-Path Domain Ontology (`AGENTS.md` §1.3, `docs/architecture.md` §0):
  1. `Objective` (`HardInvariants`, `OperationalSLOs`, `VariationEnvelope`, `ObjectiveVerdict`)
  2. `EmbodiedWorld` (`WorldContractDigest`, `validate_sam3_dependencies`)
  3. `EvolutionEngine` (`EvolutionOutcome`)
  4. `ExecutableKnowledge` (`ExecutableKnowledgeBase`, `ExecutableSkill`, `EmpiricalInvariant`)
  5. `GovernedRuntime`
  6. `ExecutionEvidence` (`SystemDiagnosisReport`, `FeedbackRoute`, `TriPathRouter`)
"""
from __future__ import annotations

from .embodied_world import EmbodiedWorld, WorldContractDigest, validate_sam3_dependencies
from .evolution_engine import EvolutionEngine, EvolutionOutcome
from .execution_evidence import (
    ExecutionEvidence,
    FeedbackRoute,
    PATH_0_RUNTIME_RESOLUTION,
    PATH_1_POLICY_EVOLUTION,
    PATH_2_SYSTEM_DIAGNOSIS,
    PATH_OBJECTIVE_SATISFIED,
    PATH_QUARANTINED_EVAL,
    SystemDiagnosisReport,
    TriPathRouter,
)
from .governed_runtime import GovernedRuntime
from .knowledge_base import (
    AuditTraceStore,
    EmpiricalInvariant,
    ExecutableKnowledge,
    ExecutableKnowledgeBase,
    ExecutableSkill,
)
from .objective import (
    HardInvariants,
    Objective,
    ObjectiveVerdict,
    OperationalSLOs,
    VariationEnvelope,
)

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "AuditTraceStore",
    "EmbodiedWorld",
    "EmpiricalInvariant",
    "EvolutionEngine",
    "EvolutionOutcome",
    "ExecutableKnowledge",
    "ExecutableKnowledgeBase",
    "ExecutableSkill",
    "ExecutionEvidence",
    "FeedbackRoute",
    "GovernedRuntime",
    "HardInvariants",
    "Objective",
    "ObjectiveVerdict",
    "OperationalSLOs",
    "PATH_0_RUNTIME_RESOLUTION",
    "PATH_1_POLICY_EVOLUTION",
    "PATH_2_SYSTEM_DIAGNOSIS",
    "PATH_OBJECTIVE_SATISFIED",
    "PATH_QUARANTINED_EVAL",
    "SystemDiagnosisReport",
    "TriPathRouter",
    "VariationEnvelope",
    "WorldContractDigest",
    "validate_sam3_dependencies",
]
