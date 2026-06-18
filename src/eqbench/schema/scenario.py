"""Scenario configuration and dynamic state definitions."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from eqbench.schema.base import AssistantRelationship
from eqbench.schema.persona import Persona, PersonaState
from eqbench.schema.registry import (
    CoreAdjacentAttributeDef,
    CoreIssueDef,
    ModifierDef,
    PresentingIssueDef,
)


# Backward compatibility for older tests/imports.
DynamicState = PersonaState



class ScenarioConfig(BaseModel):
    """Complete scenario assembled from registry items."""

    id: str

    # The assistant's role/relationship to the user
    assistant_relationship: AssistantRelationship

    # The surface complaint
    presenting_issue: PresentingIssueDef

    # Hidden root cause (never directly revealed to assistant)
    core_issue: CoreIssueDef

    # Clues that may be revealed if trust is sufficient
    core_adjacent_attributes: list[CoreAdjacentAttributeDef]

    # Situational context
    modifiers: list[ModifierDef]

    # Sensitivities - specific triggers or vulnerabilities
    sensitivities: list[ModifierDef] = Field(default_factory=list)

    # Preferences - desired interaction styles
    preferences: list[ModifierDef] = Field(default_factory=list)

    # Behavioral traits
    persona: Persona

    # Initial dynamic state - uses PersonaState with comprehensive tracking
    initial_state: PersonaState = Field(default_factory=PersonaState)

    # Optional source/type metadata. Randomly generated scenarios leave these unset.
    source_type: Literal["generated", "hand_authored"] = "generated"
    task_type: str | None = None
    split: Literal["test", "train", "eval"] | None = None

    # Rich hidden metadata for hand-authored scenarios. This is preserved in the
    # dataset and can be shown to the persona simulator and judges, but is never
    # shown to the evaluated model.
    hand_authored: dict[str, Any] | None = None
