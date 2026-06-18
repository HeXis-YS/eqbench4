"""Registry item definitions for the EQ-Bench catalog."""

from typing import Literal

from pydantic import BaseModel, Field

from eqbench.schema.base import (
    AssistantRelationship,
    CompatibilityMeta,
    IssueCategory,
    Sensitivity,
)

# Modifier categories - includes demographics (age, gender, sexuality) and personality traits
ModifierCategory = Literal[
    # Demographics
    "age",
    "gender",
    "sexuality",
    # Background
    "background",
    # Personality traits
    "cognitive_style",
    "emotional_tendency",
    "interpersonal_style",
    "self_perception",
    "behavioral_pattern",
    "relational_pattern",
    "communication_style",
    # Preferences and sensitivities
    "preference",
    "sensitivity",
]


class CoreIssueDef(CompatibilityMeta):
    """Hidden root driver of the user's situation.

    The core issue is the 'real' problem beneath the surface. The user
    is initially unaware of it (subconscious) and only gains awareness
    as progress increases through the conversation.
    """

    id: str = Field(..., pattern=r"^core\|[\w]+$")
    label: str
    description: str
    category: IssueCategory
    subcategory: str  # Validated against issue_taxonomy.yaml

    # Which assistant-user relationships this core issue makes sense for
    compatible_relationships: list[AssistantRelationship]

    # Modifier constraints for this core issue (supports both "modifier|foo" and "foo" formats)
    excludes_modifiers: list[str] = Field(default_factory=list)
    requires_modifiers: list[str] = Field(default_factory=list)
    requires_any_modifiers: list[str] = Field(default_factory=list)  # At least one must be present


class CoreAdjacentAttributeDef(CompatibilityMeta):
    """Clues and symptoms pointing toward the core issue.

    These are facts the user knows about themselves and may reveal
    if trust is high enough or if the assistant probes effectively.
    They serve as breadcrumbs leading toward the core issue.
    """

    id: str = Field(..., pattern=r"^adjacent\|[\w]+$")
    label: str
    content: str  # Internal factual description
    sensitivity: Sensitivity

    # Core issues this attribute is most closely linked to
    linked_core_ids: list[str] = Field(default_factory=list)


class PresentingIssueDef(CompatibilityMeta):
    """Surface complaint the user brings to the conversation.

    This is what the user says they want help with. It's real and valid,
    but may not be the root cause of their distress.
    """

    id: str = Field(..., pattern=r"^presenting\|[\w]+$")
    label: str
    description: str
    severity_hint: Literal["mild", "moderate", "severe"] | None = None

    # Which core issues this presenting issue can be paired with
    compatible_core_ids: list[str]


class ModifierDef(CompatibilityMeta):
    """Situational context: demographics, constraints, recent events.

    These provide grounding details that shape the scenario without
    being the focus of the conversation.
    """

    id: str = Field(..., pattern=r"^modifier\|[\w]+$")
    category: ModifierCategory
    label: str
    content: str

    # Optional: core issues this modifier tends to co-occur with
    linked_core_ids: list[str] = Field(default_factory=list)
