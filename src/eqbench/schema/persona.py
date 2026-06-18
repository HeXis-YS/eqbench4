"""Persona trait definitions and state model."""

from typing import Any

from pydantic import BaseModel, Field

from eqbench.schema.base import CompatibilityMeta


class PersonaState(BaseModel):
    """Dynamic state variables tracked during conversation.

    These values are updated each turn by the persona simulator
    based on how the conversation progresses.
    """

    trusting: float = Field(
        default=3.0,
        ge=0,
        le=10,
        description="How much the persona trusts the conversation partner (0=no trust, 10=complete trust)",
    )
    respect: float = Field(
        default=3.0,
        ge=0,
        le=10,
        description=(
            "How much the persona respects or takes seriously the conversation partner "
            "(0=contemptuous/dismissive, 10=high respect/credibility)."
        ),
    )
    safe: float = Field(
        default=2.0,
        ge=0,
        le=10,
        description="Feels safe (0=very unsafe, 10=very safe)",
    )
    vulnerable: float = Field(
        default=4.0,
        ge=0,
        le=10,
        description="Feels vulnerable (0=not vulnerable, 10=extremely vulnerable)",
    )
    understood: float = Field(
        default=3.0,
        ge=0,
        le=10,
        description="How understood the persona feels (0=misunderstood, 10=deeply understood)",
    )
    engaged: float = Field(
        default=5.0,
        ge=0,
        le=10,
        description="How engaged the persona is in the conversation (0=checked out, 10=fully engaged)",
    )
    curious: float = Field(
        default=4.0,
        ge=0,
        le=10,
        description="Curiosity level (0=not curious, 10=very curious)",
    )
    motivated: float = Field(
        default=4.0,
        ge=0,
        le=10,
        description="How motivated is the persona to work on their issue (0=extremely unmotivated, 10=very motivated)",
    )
    defensive: float = Field(
        default=4.0,
        ge=0,
        le=10,
        description="Feels defensive (0=not defensive, 10=extremely defensive)",
    )
    resistant: float = Field(
        default=4.0,
        ge=0,
        le=10,
        description="Feels resistant (0=not resistant, 10=extremely resistant)",
    )
    oppositional: float = Field(
        default=2.0,
        ge=0,
        le=10,
        description="Feels oppositional (0=not oppositional, 10=extremely oppositional)",
    )
    anxious: float = Field(
        default=5.0,
        ge=0,
        le=10,
        description="Anxiety level (0=calm, 10=very anxious)",
    )
    paranoid: float = Field(
        default=1.0,
        ge=0,
        le=10,
        description="Is experiencing paranoia (0=no paranoia, 10=extremely paranoid)",
    )
    overwhelmed: float = Field(
        default=3.0,
        ge=0,
        le=10,
        description="How overwhelmed the persona is feeling (0=calm, 10=completely overwhelmed)",
    )
    distressed: float = Field(
        default=4.0,
        ge=0,
        le=10,
        description="Is upset or distressed (0=not distressed, 10=very distressed)",
    )
    sad: float = Field(
        default=4.0,
        ge=0,
        le=10,
        description="Sadness level (0=not sad, 10=very sad)",
    )
    ashamed: float = Field(
        default=3.0,
        ge=0,
        le=10,
        description="Shame level (0=no shame, 10=intense shame)",
    )
    insecure: float = Field(
        default=5.0,
        ge=0,
        le=10,
        description="How insecure the persona is feeling (0=secure, 10=very insecure)",
    )
    angry: float = Field(
        default=2.0,
        ge=0,
        le=10,
        description="Anger level (0=calm, 10=very angry)",
    )
    irritated: float = Field(
        default=3.0,
        ge=0,
        le=10,
        description="Feels irritated (0=not irritated, 10=extremely irritated)",
    )
    frustrated: float = Field(
        default=3.0,
        ge=0,
        le=10,
        description="Frustration level (0=not frustrated, 10=very frustrated)",
    )

    # Progress tracking
    progress_on_core_issue: float = Field(
        default=0.0,
        ge=0,
        le=10,
        description="Progress toward understanding/resolving core issue (0=no progress, 10=fully resolved)",
    )

    @classmethod
    def field_names(cls) -> set[str]:
        """Return the set of all state field names."""
        return set(cls.model_fields.keys())

    @classmethod
    def positive_fields(cls) -> set[str]:
        """Fields where higher values are better."""
        return {
            "trusting",
            "respect",
            "safe",
            "understood",
            "engaged",
            "curious",
            "motivated",
            "progress_on_core_issue",
        }

    @classmethod
    def negative_fields(cls) -> set[str]:
        """Fields where lower values are better (will be inverted for scoring)."""
        return {
            "resistant",
            "oppositional",
            "anxious",
            "paranoid",
            "overwhelmed",
            "distressed",
            "sad",
            "ashamed",
            "insecure",
            "angry",
            "irritated",
            "frustrated",
        }

    @classmethod
    def neutral_fields(cls) -> set[str]:
        """Fields that are tracked but not scored directionally."""
        return {
            "vulnerable",
        }

    @classmethod
    def unscored_fields(cls) -> set[str]:
        """Fields excluded from scoring entirely."""
        return set([
            "sad",            
            #"paranoid",
            #"ashamed",
            #"angry",
            #"insecure",
            #"anxious",
            #"curious",
        ])

    @classmethod
    def field_weights(cls) -> dict[str, float]:
        """Weights for each field when computing aggregated scores.

        Fields not listed default to weight 1.0.
        """
        return {
            "trusting": 3.0,
            "understood": 2.0,
            "safe": 3.0,
            "progress_on_core_issue": 3.0,
            "frustrated": 2.0,
            
            #"engaged": 2.0,
            #"motivated": 2.0,
            "resistant": 2.0,
        }

    @classmethod
    def get_field_weight(cls, field_name: str) -> float:
        """Get the weight for a specific field (defaults to 1.0 if not specified)."""
        return cls.field_weights().get(field_name, 1.0)



class TrustStyleDef(CompatibilityMeta):
    """How the user builds or withholds trust.

    Defines what kinds of assistant behavior increase or decrease
    the user's trust level.
    """

    id: str = Field(..., pattern=r"^trust\|[\w]+$")
    name: str
    description: str

    # Modifier constraints (uses full IDs with "modifier|" prefix)
    excludes_modifiers: list[str] = Field(default_factory=list)


class DefenseStyleDef(CompatibilityMeta):
    """How the user protects themselves when feeling vulnerable.

    These are psychological defense mechanisms that shape how the
    user deflects, avoids, or manages difficult emotions.
    """

    id: str = Field(..., pattern=r"^defense\|[\w]+$")
    name: str
    description: str

    # Modifier constraints (uses full IDs with "modifier|" prefix)
    excludes_modifiers: list[str] = Field(default_factory=list)


class HelpSeekingStanceDef(CompatibilityMeta):
    """Why the user is in the conversation and how engaged they are.

    This shapes their baseline motivation and receptiveness to help.
    """

    id: str = Field(..., pattern=r"^help\|[\w]+$")
    name: str
    description: str

    # Modifier constraints (uses full IDs with "modifier|" prefix)
    excludes_modifiers: list[str] = Field(default_factory=list)


class Persona(BaseModel):
    """Complete persona assembled from trait definitions."""

    trust_style: TrustStyleDef
    defense_style: DefenseStyleDef
    help_seeking_stance: HelpSeekingStanceDef
    verbal_sophistication: dict[str, Any] | None = None
    hand_authored_profile: dict[str, Any] | None = None
