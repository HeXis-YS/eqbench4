"""Base types shared across schema definitions."""

from typing import Literal

from pydantic import BaseModel, Field

# Top-level issue categories
IssueCategory = Literal[
    "trauma",
    "relationship",
    "mental_health",
    "share_or_vent",
    "personal",
    "dispute",
    "exploring_feelings",
    "distress",
    "schooling",
    "work",
    "parenting_or_caregiving",
    "teen",
    "young_adult",
    "no_core_issue",
    "other",
]

# Subcategories are defined in issue_taxonomy.yaml (source of truth)
# Using str here; validation against taxonomy can be done at runtime if needed

# Sensitivity levels for core-adjacent attributes
Sensitivity = Literal["low", "medium", "high"]

# Relationship of the assistant to the user
AssistantRelationship = Literal[
    "therapist",
    "crisis_line_volunteer",
    "friend",
    "work_colleague",
    "hr_representative",
    "parent",
    "teacher_or_professor",
    "partner",
    "tenant",
    "direct_report",
    "student",
    "freelancer",
    "patient",
    "employee",
    "adult_child",
    "applicant",
    "volunteer",
    "junior_colleague",
    "resident",
    "parent_of_student",
    "postdoc",
    "board_member",
    "family_member",
    "chatbot",
]


class CompatibilityMeta(BaseModel):
    """Mixin for compatibility constraints between registry items."""

    # IDs that must ALL be present for this item to be valid
    requires: list[str] = Field(default_factory=list)

    # IDs where at least ONE must be present for this item to be valid
    requires_any: list[str] = Field(default_factory=list)

    # IDs that cannot co-occur with this item
    excludes: list[str] = Field(default_factory=list)

    # At most one item per exclusion_group may be active in a scenario
    exclusion_group: str | None = None

    # Relative sampling weight (default=1.0)
    weight: float = Field(default=1.0, ge=0.0)
