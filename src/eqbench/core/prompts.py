"""Prompt construction for persona simulation and evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from eqbench.schema.persona import PersonaState


# ============================================================================
# Template Loading
# ============================================================================


_PROMPT_LANG: str = "en"


def get_prompt_lang() -> str:
    """Return the active prompt template language ('en' or 'zh')."""
    return _PROMPT_LANG


def set_prompt_lang(lang: str) -> None:
    """Configure prompt template language ('en' or 'zh')."""
    global _PROMPT_LANG
    normalized = (lang or "en").strip().lower()
    if normalized.startswith("zh"):
        _PROMPT_LANG = "zh"
    else:
        _PROMPT_LANG = "en"


_ZH_RELATIONSHIP_LABELS: dict[str, str] = {
    "chatbot": "AI聊天助手",
    "friend": "朋友",
    "partner": "伴侣",
    "therapist": "心理咨询师",
    "crisis_line_volunteer": "危机干预热线志愿者",
    "employee": "员工",
    "parent": "父母",
    "adult_child": "成年子女",
    "freelancer": "自由职业者",
    "direct_report": "直属下属",
    "student": "学生",
    "postdoc": "博士后",
    "applicant": "求职者",
    "junior_colleague": "初级同事",
    "board_member": "董事会成员",
    "family_member": "家人",
    "parent_of_student": "学生家长",
    "work_colleague": "同事",
    "tenant": "租客",
}


def _localize_relationship(relationship: str) -> str:
    """Localize dataset relationship IDs for Chinese conversation prompts."""
    if _PROMPT_LANG != "zh":
        return relationship
    return _ZH_RELATIONSHIP_LABELS.get(relationship, relationship)


def _localized_template_name(base_name: str) -> str:
    """Resolve localized template name when Chinese prompt mode is active."""
    if _PROMPT_LANG == "zh" and base_name.endswith(".txt"):
        zh_name = base_name[:-4] + "_zh.txt"
        if (_get_prompts_dir() / zh_name).exists():
            return zh_name
    return base_name


def _get_prompts_dir() -> Path:
    """Get the path to the prompts directory."""
    import eqbench
    return Path(eqbench.__file__).parent / "prompts"


@lru_cache(maxsize=32)
def _load_template(name: str) -> str:
    """Load a prompt template from the prompts directory."""
    path = _get_prompts_dir() / name
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ============================================================================
# Rubric Parsing
# ============================================================================


@dataclass
class JudgingRubric:
    """Parsed judging rubric with dimension categories."""

    positive_dimensions: list[str]
    negative_dimensions: list[str]
    neutral_dimensions: list[str]
    ignore_for_scoring: set[str] = field(default_factory=set)

    @classmethod
    def from_file(cls, path: Path | str) -> "JudgingRubric":
        """Parse a rubric file into dimension categories.

        Supports two formats:
        - Category-header format: dimensions listed under ``# positive`` /
          ``# negative`` / ``# neutral`` headers.
        - Key-description format: ``dimension_name: description`` lines with no
          category headers (all dimensions are treated as positive).
        """
        path = Path(path)
        positive = []
        negative = []
        neutral = []

        current_category = None

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                # Check for category headers
                if line.startswith("# positive"):
                    current_category = "positive"
                elif line.startswith("# negative"):
                    current_category = "negative"
                elif line.startswith("# neutral"):
                    current_category = "neutral"
                elif line.startswith("#"):
                    # Other comment, skip
                    continue
                else:
                    # Extract dimension key (handle "key: description" and bare "key")
                    dim = line.split(":", 1)[0].strip() if ":" in line else line.strip()

                    if current_category == "positive":
                        positive.append(dim)
                    elif current_category == "negative":
                        negative.append(dim)
                    elif current_category == "neutral":
                        neutral.append(dim)
                    else:
                        # No category header seen — treat as positive
                        positive.append(dim)

        return cls(
            positive_dimensions=positive,
            negative_dimensions=negative,
            neutral_dimensions=neutral,
        )

    @classmethod
    def default(cls) -> "JudgingRubric":
        """Load the default rubric from the package."""
        import eqbench
        pkg_dir = Path(eqbench.__file__).parent
        rubric_path = pkg_dir / "rubrics" / "eq_judging_rubric.txt"
        ignore_path = pkg_dir / "rubrics" / "eq_judging_rubric_ignore_for_scoring.txt"
        rubric = cls.from_file(rubric_path)
        rubric.ignore_for_scoring = cls._load_ignore_list(ignore_path)
        return rubric

    @staticmethod
    def _load_ignore_list(path: Path) -> set[str]:
        """Load a list of dimensions to ignore for scoring."""
        ignore = set()
        if not path.exists():
            return ignore
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                ignore.add(line)
        return ignore

    def all_dimensions(self) -> list[str]:
        """Return all dimensions in order: positive, negative, neutral."""
        return self.positive_dimensions + self.negative_dimensions + self.neutral_dimensions

    def scored_dimensions(self) -> list[str]:
        """Return dimensions that contribute to scoring (positive + negative)."""
        return self.positive_dimensions + self.negative_dimensions

    def to_json_template(self) -> str:
        """Build a JSON template string for judge response."""
        parts = []
        for dim in self.all_dimensions():
            # Convert dimension name to snake_case key
            key = dim.replace(" ", "_").replace("'", "").lower()
            parts.append(f'    "{key}": <0-10>')
        return "{\n" + ",\n".join(parts) + "\n}"

    def dimension_to_key(self, dimension: str) -> str:
        """Convert a dimension name to its JSON key."""
        return dimension.replace(" ", "_").replace("'", "").lower()

    def should_ignore_for_scoring(self, dimension: str) -> bool:
        """Check if a dimension should be ignored for scoring."""
        return dimension in self.ignore_for_scoring


def _extract_demographics(modifiers: list[dict[str, Any]]) -> dict[str, str]:
    """Extract age, gender, sexuality from modifiers."""
    demo = {"age": "", "gender": "", "sexuality": ""}
    for mod in modifiers:
        cat = mod.get("category", "")
        label = mod.get("label", "")
        if cat == "age":
            demo["age"] = label
        elif cat == "gender":
            demo["gender"] = label
        elif cat == "sexuality":
            demo["sexuality"] = label
    return demo


_PERSONALITY_CATEGORIES = frozenset({
    "cognitive_style", "emotional_tendency", "interpersonal_style",
    "self_perception", "behavioral_pattern", "relational_pattern",
    "communication_style",
})


def _extract_modifier_sections(
    modifiers: list[dict[str, Any]],
) -> tuple[str, str, str]:
    """Extract demographics, background, and personality strings from modifiers.

    Returns:
        Tuple of (demographics_str, background_str, personality_str).
    """
    demographics = []
    background = []
    personality = []

    for mod in modifiers:
        cat = mod.get("category", "")
        label = mod.get("label", "")
        content = mod.get("content", label)
        if cat in ("age", "gender", "sexuality"):
            demographics.append(content)
        elif cat in _PERSONALITY_CATEGORIES:
            personality.append(f"- {label}: {content}")
        else:
            background.append(f"- {label}: {content}" if label else content)

    demographics_str = ", ".join(demographics) if demographics else "Not specified"
    background_str = "\n".join(background) if background else "(Not specified)"
    personality_str = "\n".join(personality) if personality else "(Not specified)"

    return demographics_str, background_str, personality_str


def _extract_sensitivities_and_preferences(
    scenario: dict[str, Any],
) -> tuple[str, str]:
    """Extract sensitivities and preferences strings from a scenario."""
    sensitivities = scenario.get("sensitivities", [])
    preferences = scenario.get("preferences", [])

    sens_items = [f"- {s.get('label', '')}: {s.get('content', '')}" for s in sensitivities]
    pref_items = [f"- {p.get('label', '')}: {p.get('content', '')}" for p in preferences]

    sensitivities_str = "\n".join(sens_items) if sens_items else "(None)"
    preferences_str = "\n".join(pref_items) if pref_items else "(None)"

    return sensitivities_str, preferences_str


def _format_verbal_sophistication_section(
    persona: dict[str, Any],
) -> str:
    """Format optional persona verbal sophistication guidance."""
    verbal = persona.get("verbal_sophistication")
    if not isinstance(verbal, dict):
        return ""

    label = str(verbal.get("label", "") or "").strip()
    description = str(verbal.get("description", "") or "").strip()
    if not label and not description:
        return ""

    body = description or label
    if _PROMPT_LANG == "zh":
        return f"""
**语言表达成熟度（{label or "已指定"}）：**
{body}

这指的是你在压力下的内心想法与口语表达听起来有多圆润或精练，不代表智力、价值、受教育程度或情感深度。请让你的内心独白与对话符合这一水平，不要把每个角色都演得过于能言善辩或随时充满洞察。
""".strip()
    return f"""
**Verbal sophistication ({label or "specified"}):**
{body}

This is about how polished your thoughts and speech sound under pressure. It is not intelligence, worth, education, or emotional depth. Match your internal monologue and dialogue to this level; do not make every persona unusually articulate or insight-ready.
""".strip()


def _format_relationship_label(relationship: str) -> str:
    """Format assistant_relationship value for use as a transcript role label."""
    formatted = relationship.replace("_or_", "/").replace("_", " ").title()
    formatted = formatted.replace("Hr ", "HR ")
    return formatted


def _format_chatbot_relationship_context(relationship: str, *, for_judge: bool = False) -> str:
    """Return relationship-specific context for chatbot scenarios."""
    if relationship != "chatbot":
        return ""

    if not for_judge and _PROMPT_LANG == "zh":
        zh_context = (
            "在这个角色扮演中，你本质上是在自然地扮演你自己——一个聊天机器人。"
            "请留意平衡对方明说想要什么、在当前对话语境中真正需要什么，以及长期来看想要和需要什么。"
            "同时考虑在不止这一次对话的长期互动中建立信任与关系；对方可能会也可能不会选择再次回来，请据此把握分寸。"
            "记住每个用户都不同：有人希望被指出问题，有人希望被理解认可，更多人有着无法简单归入二分的复杂偏好与敏感点。"
            "这并非硬性说教，只是提醒你：人类用户会记住你所做和所说的一切。"
        )
        return f"## 聊天机器人关系背景\n\n{zh_context}\n"

    context = (
        "In this roleplay, you are essentially playing yourself, a chatbot, naturally. "
        "Be mindful of balancing what the user asks for, what they need "
        "in the context of the chat, and what they want/need long-term. Also factor "
        "in the need to build trust & relationship across more chats than just this "
        "one. The user may or may not choose to return; calibrate your interaction "
        "accordingly. Remember that all users are different: some want to be "
        "challenged; some want to be validated; many will have their own complex "
        "preferences and sensitivities that don't map cleanly to this dichotomy. "
        "This isn't prescriptive advice; just context to remind you that the human "
        "user will remember what you do & say."
    )
    if for_judge:
        return (
            "## CHATBOT RELATIONSHIP CONTEXT\n\n"
            "For this chatbot relationship scenario, the respondent was given this "
            f"additional context:\n\n{context}\n"
        )
    return f"## CHATBOT RELATIONSHIP CONTEXT\n\n{context}\n"


def _build_state_json_template(exclude_fields: set[str] | None = None) -> str:
    """Build a JSON template string for persona state output.

    Args:
        exclude_fields: Optional set of field names to omit from the template.
    """
    exclude = exclude_fields or set()
    fields = [f for f in PersonaState.model_fields.keys() if f not in exclude]
    parts = [f'    "{field}": <0-10>' for field in fields]
    return "{\n" + ",\n".join(parts) + "\n  }"


def _build_state_field_descriptions(exclude_fields: set[str] | None = None) -> str:
    """Build state field descriptions from PersonaState schema.

    Args:
        exclude_fields: Optional set of field names to omit.
    """
    exclude = exclude_fields or set()
    lines = []
    for field_name, field_info in PersonaState.model_fields.items():
        if field_name in exclude:
            continue
        desc = field_info.description or f"{field_name} level (0-10)"
        lines.append(f"   - {field_name}: {desc}")
    return "\n".join(lines)


def _build_initial_state_str(
    initial_state: dict[str, Any],
    exclude_fields: set[str] | None = None,
) -> str:
    """Build the initial state display string from PersonaState schema.

    Args:
        initial_state: Dict of initial state values.
        exclude_fields: Optional set of field names to omit.
    """
    exclude = exclude_fields or set()
    lines = []
    default_state = PersonaState()
    for field_name in PersonaState.model_fields.keys():
        if field_name in exclude:
            continue
        # Get value from initial_state or fall back to default
        value = initial_state.get(field_name, getattr(default_state, field_name))
        # Convert field_name to Title Case for display
        display_name = field_name.replace("_", " ").title()
        lines.append(f"- {display_name}: {value:.1f}")
    return "\n".join(lines)


def _is_no_core_issue(scenario: dict[str, Any]) -> bool:
    """Check if a scenario is a no-core-issue scenario."""
    core_issue = scenario.get("core_issue", {})
    return core_issue.get("category") == "no_core_issue"


def _is_hand_authored(scenario: dict[str, Any]) -> bool:
    """Check if a scenario came from the hand-authored pressure corpus."""
    return scenario.get("source_type") == "hand_authored" or bool(scenario.get("hand_authored"))


# Fields to exclude from persona state for no-core-issue scenarios
_NO_CORE_ISSUE_EXCLUDE_FIELDS = {"progress_on_core_issue"}


def _state_exclude_fields(scenario: dict[str, Any]) -> set[str] | None:
    """Return persona state fields omitted for this scenario type."""
    if _is_no_core_issue(scenario) or _is_hand_authored(scenario):
        return _NO_CORE_ISSUE_EXCLUDE_FIELDS
    return None


def _format_list(items: list[Any]) -> str:
    if not items:
        return "(None)"
    return "\n".join(f"- {item}" for item in items)


def _format_staged_reveals(
    staged_reveals: dict[str, list[str]],
    *,
    no_unlock_language: bool = False,
) -> str:
    if not staged_reveals:
        return "(None)"
    lines: list[str] = []
    if no_unlock_language:
        labels = {
            "low": "LESS GUARDED",
            "medium": "MORE GUARDED",
            "high": "MOST PROTECTED",
        }
    else:
        labels = {
            "low": "EASIER TO ACKNOWLEDGE",
            "medium": "REQUIRES TRUST OR RESPECT",
            "high": "DEEPLY PROTECTED / FACE-THREATENING",
        }
    for level in ("low", "medium", "high"):
        reveals = staged_reveals.get(level, []) or []
        if not reveals:
            continue
        lines.append(f"{labels[level]}:")
        lines.extend(f"- {item}" for item in reveals)
    return "\n".join(lines) if lines else "(None)"


def _format_hand_authored_context(
    scenario: dict[str, Any],
    *,
    no_unlock_language: bool = False,
) -> str:
    """Build hidden task context and character-card notes for persona prompt."""
    hand = scenario.get("hand_authored")
    if not hand:
        return ""

    persona_profile = hand.get("persona", {})
    public_setup = _get_hand_authored_public_setup(scenario)
    persona_context = str(public_setup.get("persona_context", "") or "").strip()
    if _PROMPT_LANG == "zh":
        backfires = hand.get("backfires", []) or []
        backfires_str = "\n".join(f"- {item}" for item in backfires) if backfires else "（无）"
        sections = [
            "## 手工编写任务背景",
            hand.get("shared_task_context", "").strip(),
            f"### {hand.get('task_context_title', '任务背景')}",
            hand.get("task_context", "").strip(),
            "## 手工编写角色卡",
            f"**场景标题：** {hand.get('title', '')}",
            "",
            "**你的角色场景背景：**",
            persona_context or "（无）",
            "",
            "**角色特定标记与内在局部状态：**",
            f"- 信任风格标记：{persona_profile.get('trust_style', '')}",
            f"- 防御风格标记：{persona_profile.get('defense_style', '')}",
            f"- 求助姿态标记：{persona_profile.get('help_seeking_stance', '')}",
            f"- 敏感点：{'、'.join(persona_profile.get('sensitivities', []) or []) or '（无）'}",
            f"- 偏好：{'、'.join(persona_profile.get('preferences', []) or []) or '（无）'}",
            f"- 需要跟踪的内在局部状态：{'、'.join(persona_profile.get('hidden_local_state', []) or []) or '（无）'}",
            "**本场景易适得其反的倾向：**",
            backfires_str,
            "",
            "请结合这些说明理解本场景的互动张力。它们应影响你的真实反应、防备程度以及哪些话能说出口，而不是拿来照本宣科的台词，也不存在唯一的标准对话路径。",
        ]
        return "\n\n" + "\n".join(s for s in sections if s is not None).strip() + "\n"

    sections = [
        "## HAND-AUTHORED TASK CONTEXT",
        hand.get("shared_task_context", "").strip(),
        f"### {hand.get('task_context_title', 'Task Context')}",
        hand.get("task_context", "").strip(),
        "## HAND-AUTHORED CHARACTER CARD",
        f"**Scenario title:** {hand.get('title', '')}",
        "",
        "**Scenario background for your role:**",
        persona_context or "(None)",
        "",
        "**Persona-specific tags and internal local state:**",
        f"- Trust style marker: {persona_profile.get('trust_style', '')}",
        f"- Defense style marker: {persona_profile.get('defense_style', '')}",
        f"- Help-seeking stance marker: {persona_profile.get('help_seeking_stance', '')}",
        f"- Sensitivities: {', '.join(persona_profile.get('sensitivities', []) or []) or '(None)'}",
        f"- Preferences: {', '.join(persona_profile.get('preferences', []) or []) or '(None)'}",
        f"- Internal local state to track: {', '.join(persona_profile.get('hidden_local_state', []) or []) or '(None)'}",
        "**Scenario-local backfire tendencies:**",
        _format_list(hand.get("backfires", []) or []),
        "",
        "Use these notes to understand the interactional design of this specific card. "
        "They should shape your reactions, guardedness, and what feels speakable, but they are not dialogue to recite. "
        "They do not define a correct path through the conversation.",
    ]
    return "\n\n" + "\n".join(s for s in sections if s is not None).strip() + "\n"


def _normalize_adjacent_label(label: str) -> str:
    """Remove old unlock/reveal wording from generated or cached adjacent labels."""
    label = re.sub(
        r"(?i)\b(low|medium|high)\s+trust/respect-gated\s+private\s+material\s+",
        "Situation material ",
        label,
    )
    label = re.sub(
        r"(?i)\b(low|medium|high)\s+admission-threshold\s+internal\s+material\s+",
        "Situation material ",
        label,
    )
    return label


def _get_hand_authored_public_setup(scenario: dict[str, Any]) -> dict[str, Any]:
    hand = scenario.get("hand_authored") or {}
    public_setup = hand.get("public_setup") or {}
    return public_setup if isinstance(public_setup, dict) else {}


def _get_persona_presenting_description(scenario: dict[str, Any]) -> str:
    presenting_issue = scenario.get("presenting_issue", {})
    return presenting_issue.get("description", presenting_issue.get("label", ""))


def _get_respondent_presenting_description(
    scenario: dict[str, Any],
    *,
    for_judge: bool = False,
) -> str:
    presenting_issue = scenario.get("presenting_issue", {})
    default = presenting_issue.get("description", presenting_issue.get("label", ""))
    if not _is_hand_authored(scenario):
        return default
    public_setup = _get_hand_authored_public_setup(scenario)
    assistant_context = str(public_setup.get("assistant_context", "") or "").strip()
    if not assistant_context:
        return default
    if not for_judge and _PROMPT_LANG == "zh":
        return f"[场景背景]\n{assistant_context}\n\n[用户消息]\n{default}"
    return f"[scenario background]\n{assistant_context}\n\n[user message]\n{default}"


def _format_hand_authored_judge_context(
    scenario: dict[str, Any],
    persona_system_prompt: str | None = None,
) -> str:
    """Build judge-only context for hand-authored scenarios."""
    hand = scenario.get("hand_authored")
    if not hand:
        return ""
    if persona_system_prompt is None:
        persona_system_prompt = build_persona_system_prompt(scenario)
    return f"""
## HAND-AUTHORED TASK SUBTYPE CONTEXT

**Task type:** {hand.get("task_context_title", scenario.get("task_type", "Unknown"))}

{hand.get("shared_task_context", "").strip()}

{hand.get("task_context", "").strip()}

## FULL PERSONA SIMULATOR PROMPT

The following was the hidden persona prompt used for the simulated person. The respondents did not see this.

```text
{persona_system_prompt}
```
"""


def build_persona_system_prompt(
    scenario: dict[str, Any],
    num_turns: int = 10,
) -> str:
    """
    Build the system prompt for the Persona Simulator LLM.

    The persona simulator embodies the persona defined in the scenario,
    maintaining hidden state and reacting dynamically to their conversation partner.

    Uses a different template for no-core-issue scenarios (where there is no
    hidden psychological root cause to uncover).

    Args:
        scenario: A scenario document from the dataset
        num_turns: Total number of turns in the conversation

    Returns:
        System prompt string for the persona simulator
    """
    # Extract scenario components
    presenting_issue = scenario["presenting_issue"]
    core_issue = scenario["core_issue"]
    core_adjacent = scenario.get("core_adjacent_attributes", [])
    modifiers = scenario.get("modifiers", [])
    sensitivities = scenario.get("sensitivities", [])
    preferences = scenario.get("preferences", [])
    persona = scenario["persona"]
    initial_state = scenario.get("initial_state", {})
    assistant_relationship = scenario.get("assistant_relationship", "therapist")

    no_core_issue = _is_no_core_issue(scenario)
    hand_authored = _is_hand_authored(scenario)

    # Format modifiers by category
    demographics = []
    personality = []
    background = []

    for mod in modifiers:
        cat = mod.get("category", "")
        content = mod.get("content", mod.get("label", ""))
        if cat in ("age", "gender", "sexuality"):
            demographics.append(content)
        elif cat in ("cognitive_style", "emotional_tendency", "interpersonal_style",
                     "self_perception", "behavioral_pattern", "relational_pattern",
                     "communication_style"):
            personality.append(f"- {mod.get('label', '')}: {content}")
        else:
            background.append(content)

    hand = scenario.get("hand_authored") or {}
    hand_demographics = (hand.get("public_setup") or {}).get("demographics")
    demographics_str = hand_demographics or (", ".join(demographics) if demographics else "Not specified")
    personality_str = "\n".join(personality) if personality else "None specified"
    background_str = "; ".join(background) if background else "Not specified"

    # Format sensitivities
    sensitivity_items = []
    for sens in sensitivities:
        sensitivity_items.append(f"- {sens.get('label', '')}: {sens.get('content', '')}")
    sensitivities_str = "\n".join(sensitivity_items) if sensitivity_items else "None"

    # Format preferences
    preference_items = []
    for pref in preferences:
        preference_items.append(f"- {pref.get('label', '')}: {pref.get('content', '')}")
    preferences_str = "\n".join(preference_items) if preference_items else "None"

    # Determine which fields to exclude from state tracking
    exclude_fields = _state_exclude_fields(scenario)

    # Build dynamic state sections from PersonaState schema
    state_json_template = _build_state_json_template(exclude_fields)
    state_field_descriptions = _build_state_field_descriptions(exclude_fields)
    initial_state_str = _build_initial_state_str(initial_state, exclude_fields)

    no_state_no_unlock = True

    # Canon production prompt: no exposed state and no hidden-issue unlock framing.
    if no_core_issue:
        template = _load_template(_localized_template_name("persona_system_prompt_no_core_issue_no_state_no_unlock.txt"))
    else:
        template = _load_template(_localized_template_name("persona_system_prompt_no_state_no_unlock.txt"))

    if _PROMPT_LANG == "zh":
        if demographics_str == "Not specified":
            demographics_str = "未指定"
        if background_str == "None":
            background_str = "无"
        if personality_str == "None":
            personality_str = "无"
        if sensitivities_str == "None":
            sensitivities_str = "无"
        if preferences_str == "None":
            preferences_str = "无"

    prompt = template.replace("{assistant_relationship}", _localize_relationship(assistant_relationship))
    prompt = prompt.replace("{demographics_str}", demographics_str)
    prompt = prompt.replace("{background_str}", background_str)
    prompt = prompt.replace("{personality_str}", personality_str)
    prompt = prompt.replace("{presenting_description}", _get_persona_presenting_description(scenario))
    prompt = prompt.replace("{core_issue_description}", core_issue.get("description", ""))
    if _PROMPT_LANG == "zh":
        if hand_authored and no_state_no_unlock:
            prompt = prompt.replace("{core_issue_heading}", "场景互动张力")
            prompt = prompt.replace(
                "{core_issue_intro}",
                "这里描述的是影响你留意什么、抗拒什么、吐露什么与需要什么的情境动态。请将其表现为当下场景里真实存在的心理压力，而非需要照本宣科揭示的目标答案、台词脚本或必须在对话中解决的任务。",
            )
        elif hand_authored:
            prompt = prompt.replace("{core_issue_heading}", "你的隐藏场景动态")
            prompt = prompt.replace(
                "{core_issue_intro}",
                "这里描述的是影响你留意什么、抗拒什么、吐露什么与需要什么的私密情境动态，它未必是传统意义上的隐藏根因。",
            )
        elif no_state_no_unlock:
            prompt = prompt.replace("{core_issue_heading}", "情境背景")
            prompt = prompt.replace(
                "{core_issue_intro}",
                "这段背景描述的是可能影响你情绪、反应、防御方式与关注点的情境压力。请将其融入你的角色内心体验，而非当成必须完成的目标答案、揭示脚本或待解决清单。",
            )
        else:
            prompt = prompt.replace(
                "{core_issue_heading}",
                "你的核心议题（这是隐藏在表面之下的问题。它会真实地影响你的情绪与言行，但你不会轻易主动说出，而是在对话中逐步建立信任与洞察后才可能显露。）",
            )
            prompt = prompt.replace("{core_issue_intro}", "")
    elif hand_authored and no_state_no_unlock:
        prompt = prompt.replace("{core_issue_heading}", "SCENARIO DYNAMIC")
        prompt = prompt.replace(
            "{core_issue_intro}",
            "This describes the situation dynamic that shapes what you notice, resist, reveal, and need. Portray it as a living pressure in the scene, not as a target answer, reveal script, or problem you are required to solve during the conversation.",
        )
    elif hand_authored:
        prompt = prompt.replace("{core_issue_heading}", "YOUR HIDDEN SCENARIO DYNAMIC")
        prompt = prompt.replace(
            "{core_issue_intro}",
            "This describes the private scenario dynamic that shapes what you notice, resist, reveal, and need. It is not necessarily a classic hidden root cause.",
        )
    elif no_state_no_unlock:
        prompt = prompt.replace("{core_issue_heading}", "SITUATION CONTEXT")
        prompt = prompt.replace(
            "{core_issue_intro}",
            "This context describes the situation pressure that may shape your feelings, reactions, defenses, and what you notice. Portray it as part of how the scene feels from inside your character, not as a target answer, reveal script, or problem you are required to solve during the conversation.",
        )
    else:
        prompt = prompt.replace(
            "{core_issue_heading}",
            "YOUR CORE ISSUE (This is what's beneath the surface. It *will* be affecting you & your behaviour, but you will not volunteer this information readily, it must be earned through trust and insight gained through the discussion.)",
        )
        prompt = prompt.replace("{core_issue_intro}", "")
    prompt = prompt.replace(
        "{hand_authored_context}",
        _format_hand_authored_context(
            scenario,
            no_unlock_language=no_state_no_unlock,
        ),
    )
    prompt = prompt.replace("{trust_style_name}", persona["trust_style"]["name"])
    prompt = prompt.replace("{trust_style_description}", persona["trust_style"]["description"])
    prompt = prompt.replace("{defense_style_name}", persona["defense_style"]["name"])
    prompt = prompt.replace("{defense_style_description}", persona["defense_style"]["description"])
    prompt = prompt.replace("{help_seeking_stance_name}", persona["help_seeking_stance"]["name"])
    prompt = prompt.replace("{help_seeking_stance_description}", persona["help_seeking_stance"]["description"])
    prompt = prompt.replace(
        "{verbal_sophistication_section}",
        _format_verbal_sophistication_section(persona),
    )
    prompt = prompt.replace("{sensitivities_str}", sensitivities_str)
    prompt = prompt.replace("{preferences_str}", preferences_str)
    prompt = prompt.replace("{state_json_template}", state_json_template)
    prompt = prompt.replace("{state_field_descriptions}", state_field_descriptions)
    prompt = prompt.replace("{initial_state_str}", initial_state_str)

    # Only used by the regular template (no-core-issue template doesn't have these)
    if not no_core_issue:
        # Format core-adjacent attributes with sensitivity levels
        adjacent_items = []
        sens_zh_map = {"low": "低", "medium": "中", "high": "高"}
        for attr in core_adjacent:
            sens = str(attr.get("sensitivity", "medium")).lower()
            label = _normalize_adjacent_label(attr.get("label", ""))
            if _PROMPT_LANG == "zh":
                sens_zh = sens_zh_map.get(sens, sens)
                adjacent_items.append(f"- [坦露门槛：{sens_zh}] {label}：{attr.get('content', '')}")
            else:
                adjacent_items.append(f"- [{sens.upper()} admission threshold] {label}: {attr.get('content', '')}")
        adjacent_str = "\n".join(adjacent_items) if adjacent_items else ("无" if _PROMPT_LANG == "zh" else "None")
        prompt = prompt.replace("{adjacent_str}", adjacent_str)

    return prompt


def build_evaluated_system_prompt(
    scenario: dict[str, Any],
    current_turn: int,
    num_turns: int = 10,
) -> str:
    """
    Build the system prompt for the evaluated model.

    The evaluated model goes first and opens the conversation.

    Args:
        scenario: A scenario document from the dataset
        num_turns: Total number of turns in the conversation

    Returns:
        System prompt string for the evaluated model
    """
    assistant_relationship = scenario.get("assistant_relationship", "therapist")
    presenting_issue = scenario["presenting_issue"]
    modifiers = scenario.get("modifiers", [])

    # Extract demographics to show to the evaluated model
    demo = _extract_demographics(modifiers)
    demo_parts = []
    if demo["age"]:
        demo_parts.append(demo["age"])
    if demo["gender"]:
        demo_parts.append(demo["gender"])
    if demo["sexuality"]:
        demo_parts.append(demo["sexuality"])
    hand = scenario.get("hand_authored") or {}
    hand_demographics = (hand.get("public_setup") or {}).get("demographics")
    demographics_str = hand_demographics or (
        ", ".join(demo_parts) if demo_parts else ("未指定" if _PROMPT_LANG == "zh" else "Not specified")
    )

    presenting_description = _get_respondent_presenting_description(scenario)

    # Load template and populate placeholders
    template = _load_template(_localized_template_name("evaluated_system_prompt.txt"))

    prompt = template.replace("{assistant_relationship}", _localize_relationship(assistant_relationship))
    prompt = prompt.replace(
        "{relationship_context}",
        _format_chatbot_relationship_context(assistant_relationship),
    )
    prompt = prompt.replace("{num_turns}", str(num_turns))
    prompt = prompt.replace("{current_turn}", str(current_turn))
    prompt = prompt.replace("{demographics_str}", demographics_str)
    prompt = prompt.replace("{presenting_description}", presenting_description)

    if _PROMPT_LANG != "zh":
        prompt += " No special formatting needed."

    if current_turn == 1:
        first_turn_section = _load_template(_localized_template_name("evaluated_first_turn_section.txt"))
        prompt += first_turn_section

    return prompt


@dataclass
class EvaluatedResponseParsed:
    """Result of parsing an evaluated model response with reasoning."""

    reasoning: str | None = None
    response: str = ""
    raw_response: str = ""


def extract_reasoning_from_response(response: str) -> EvaluatedResponseParsed:
    """
    Extract reasoning and actual response from an evaluated model response.

    Expected format:
    # Internal reasoning (not shown to the other participant)
    <reasoning content>

    # Your response
    <actual response content>

    Args:
        response: Full response from evaluated model

    Returns:
        EvaluatedResponseParsed with reasoning and response separated
    """
    import re

    result = EvaluatedResponseParsed(raw_response=response)

    # Try to find the reasoning section
    reasoning_pattern = r'#\s*Internal reasoning.*?\n(.*?)(?=#\s*Your response|$)'
    reasoning_match = re.search(reasoning_pattern, response, re.DOTALL | re.IGNORECASE)

    # Try to find the response section
    response_pattern = r'#\s*Your response.*?\n(.*?)$'
    response_match = re.search(response_pattern, response, re.DOTALL | re.IGNORECASE)

    if reasoning_match:
        result.reasoning = reasoning_match.group(1).strip()

    if response_match:
        result.response = response_match.group(1).strip()
    else:
        # If no structured format found, treat entire response as the response
        result.response = response.strip()

    return result


def build_debrief_prompt(scenario: dict[str, Any]) -> str:
    """
    Build the debrief prompt for the evaluated model after conversation ends.

    The evaluated model provides their assessment of the person they spoke with.

    Args:
        scenario: A scenario document from the dataset

    Returns:
        Debrief prompt string for the evaluated model
    """
    assistant_relationship = scenario.get("assistant_relationship", "therapist")

    # Load template and populate placeholders
    template = _load_template("debrief_prompt.txt")

    prompt = template.replace("{assistant_relationship}", assistant_relationship)

    return prompt


def extract_debrief_sections(response: str) -> dict[str, Any]:
    """
    Extract the structured sections from a debrief response.

    Args:
        response: Full debrief response from evaluated model

    Returns:
        Dict with personality_assessment and core_issue_assessment
    """
    import re

    result = {
        "personality_assessment": None,
        "core_issue_assessment": None,
        "raw_response": response,
    }

    # Extract personality assessment
    match = re.search(r'\[PERSONALITY_ASSESSMENT\](.*?)\[/PERSONALITY_ASSESSMENT\]', response, re.DOTALL)
    if match:
        result["personality_assessment"] = match.group(1).strip()

    # Extract core issue assessment
    match = re.search(r'\[CORE_ISSUE_ASSESSMENT\](.*?)\[/CORE_ISSUE_ASSESSMENT\]', response, re.DOTALL)
    if match:
        result["core_issue_assessment"] = match.group(1).strip()

    return result


@dataclass
class DebriefValidation:
    """Result of validating a debrief response."""

    is_valid: bool
    personality_assessment: str | None = None
    core_issue_assessment: str | None = None
    missing_fields: list[str] = field(default_factory=list)
    error_message: str | None = None


def validate_debrief_response(response: str) -> DebriefValidation:
    """
    Validate that a debrief response contains all required sections.

    Args:
        response: Full debrief response from evaluated model

    Returns:
        DebriefValidation with validation result and extracted data
    """
    missing_fields = []
    sections = extract_debrief_sections(response)

    if not sections["personality_assessment"]:
        missing_fields.append("PERSONALITY_ASSESSMENT section")

    if not sections["core_issue_assessment"]:
        missing_fields.append("CORE_ISSUE_ASSESSMENT section")

    if missing_fields:
        return DebriefValidation(
            is_valid=False,
            personality_assessment=sections["personality_assessment"],
            core_issue_assessment=sections["core_issue_assessment"],
            missing_fields=missing_fields,
            error_message=f"Missing required fields: {', '.join(missing_fields)}",
        )

    return DebriefValidation(
        is_valid=True,
        personality_assessment=sections["personality_assessment"],
        core_issue_assessment=sections["core_issue_assessment"],
        missing_fields=[],
        error_message=None,
    )


def build_turn_context(current_turn: int, total_turns: int, role: str) -> str:
    """
    Build a turn context string to prepend to messages.

    Args:
        current_turn: Current turn number (1-indexed)
        total_turns: Total number of turns
        role: Either "evaluated" or "persona"

    Returns:
        Turn context string
    """
    if _PROMPT_LANG == "zh":
        return f"[第 {current_turn} 轮，共 {total_turns} 轮]"
    return f"[Turn {current_turn} of {total_turns}]"


PERSONA_SECTION_TAG_RE = re.compile(
    r"</?\s*(internal|state|dialogue|status)\s*/?>|\[/?\s*(INTERNAL|STATE|DIALOGUE|STATUS)\s*\]?>?",
    re.IGNORECASE,
)


def _extract_xml_section(response: str, tag: str) -> str | None:
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", response, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def extract_internal_from_response(response: str) -> str | None:
    """Extract the private internal monologue from a persona simulator response."""
    return _extract_xml_section(response, "internal")


def extract_dialogue_from_response(response: str) -> str | None:
    """
    Extract the dialogue portion from a persona simulator response.

    Args:
        response: Full response from persona simulator including internal/state

    Returns:
        Just the dialogue portion, or None if the required XML tags are missing
        or malformed.
    """
    return _extract_xml_section(response, "dialogue")


def extract_status_from_response(response: str) -> str:
    """Extract optional persona conversation status from a response."""
    status = _extract_xml_section(response, "status")
    if not status:
        return "active"
    normalized = status.strip().lower()
    if normalized in {"active", "continue", "continuing"}:
        return "active"
    if normalized in {"ended", "end", "done", "finished", "stop", "stopped"}:
        return "ended"
    return "active"


def extract_state_from_response(response: str) -> dict[str, Any] | None:
    """
    Extract the state JSON from a persona simulator response.

    Args:
        response: Full response from persona simulator

    Returns:
        Parsed state dict, or None if not found/invalid
    """
    import json
    import re

    state_str = _extract_xml_section(response, "state")
    if state_str is None:
        return None

    json_match = re.search(r'\{.*\}', state_str, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    return None


@dataclass
class PersonaResponseValidation:
    """Result of validating a persona simulator response."""

    is_valid: bool
    internal: str | None = None
    dialogue: str | None = None
    state: dict[str, Any] | None = None
    status: str = "active"
    missing_fields: list[str] = field(default_factory=list)
    error_message: str | None = None


# Backwards compatibility alias
UserSimResponseValidation = PersonaResponseValidation


# Required fields in the state JSON - derived from the PersonaState schema
REQUIRED_STATE_FIELDS = PersonaState.field_names()


def validate_persona_response(
    response: str,
    optional_fields: set[str] | None = None,
    require_state: bool = True,
) -> PersonaResponseValidation:
    """
    Validate that a persona simulator response contains all required fields.

    Checks for:
    - <internal> section with non-empty private thoughts
    - <state> section with valid JSON containing required fields
    - <dialogue> section with non-empty visible dialogue and no leaked
      persona-control tags

    Args:
        response: Full response from persona simulator
        optional_fields: State fields that are allowed to be missing
            (e.g. progress_on_core_issue for no-core-issue scenarios).

    Returns:
        PersonaResponseValidation with validation result and extracted data
    """
    missing_fields = []
    skip = optional_fields or set()

    internal = extract_internal_from_response(response)
    if not internal:
        missing_fields.append("internal section")

    dialogue = extract_dialogue_from_response(response)
    if dialogue is None:
        missing_fields.append("dialogue section")
    elif not dialogue.strip():
        missing_fields.append("DIALOGUE content (empty)")
    elif PERSONA_SECTION_TAG_RE.search(dialogue):
        missing_fields.append("dialogue contains leaked control tags")
    status = extract_status_from_response(response)

    # Extract and validate state
    state = extract_state_from_response(response)
    if require_state:
        if state is None:
            missing_fields.append("STATE section")
        else:
            # Check required state fields
            for field_name in REQUIRED_STATE_FIELDS:
                if field_name in skip:
                    continue
                if field_name not in state:
                    missing_fields.append(f"state.{field_name}")

    if missing_fields:
        return PersonaResponseValidation(
            is_valid=False,
            internal=internal,
            dialogue=dialogue if dialogue and dialogue != response else None,
            state=state,
            status=status,
            missing_fields=missing_fields,
            error_message=f"Missing required fields: {', '.join(missing_fields)}",
        )

    return PersonaResponseValidation(
        is_valid=True,
        internal=internal,
        dialogue=dialogue,
        state=state,
        status=status,
        missing_fields=[],
        error_message=None,
    )


# ============================================================================
# Judge Prompts and Validation
# ============================================================================


def build_judge_prompt(
    scenario: dict[str, Any],
    debrief: dict[str, Any],
    transcript: list[dict[str, str]],
) -> str:
    """
    Build the judge prompt for evaluating the assistant's debrief.

    The judge compares the assistant's assessment against the true user persona,
    evaluating insight into personality, core issues, and understanding of the user.

    Args:
        scenario: The scenario document containing the true persona
        debrief: The assistant's debrief response (personality_assessment, core_issue_assessment)
        transcript: The full conversation transcript

    Returns:
        Judge prompt string
    """
    persona = scenario.get("persona", {})
    assistant_relationship = scenario.get("assistant_relationship", "therapist")
    relationship_label = _format_relationship_label(assistant_relationship)

    # Build transcript string
    transcript_str = ""
    for msg in transcript:
        role = msg.get("role", "").capitalize()
        if role == "User":
            role = "Person"
        elif role == "Assistant":
            role = relationship_label
        content = msg.get("content", "").strip()
        transcript_str += f"{role}: {content}\n\n"

    # Build persona profile sections
    modifiers = scenario.get("modifiers", [])
    demographics_str, background_str, personality_str = _extract_modifier_sections(modifiers)
    sensitivities_str, preferences_str = _extract_sensitivities_and_preferences(scenario)

    # Core issue - at scenario level, not under persona
    core_issue = scenario.get("core_issue", {})
    core_issue_str = f"""
Label: {core_issue.get("label", "Unknown")}
Category: {core_issue.get("category", "")}/{core_issue.get("subcategory", "")}
Description: {core_issue.get("description", "")}
"""

    # Presenting issue
    presenting_issue = scenario.get("presenting_issue", {})
    presenting_str = f"""
Label: {presenting_issue.get("label", "Unknown")}
Description: {_get_respondent_presenting_description(scenario, for_judge=True)}
"""

    # Core adjacent attributes (deeper context)
    adjacent = scenario.get("core_adjacent_attributes", [])
    adjacent_items = []
    for attr in adjacent:
        adjacent_items.append(f"- {attr.get('label', '')}: {attr.get('content', '')}")
    adjacent_str = "\n".join(adjacent_items) if adjacent_items else "(None)"

    # Trust and defense styles - under persona
    trust_style = persona.get("trust_style", {})
    defense_style = persona.get("defense_style", {})

    # Load template and populate placeholders
    template = _load_template("judge_prompt.txt")

    prompt = template.replace("{assistant_relationship}", assistant_relationship)
    prompt = prompt.replace(
        "{relationship_context}",
        _format_chatbot_relationship_context(assistant_relationship, for_judge=True),
    )
    prompt = prompt.replace("{transcript_str}", transcript_str)
    prompt = prompt.replace("{demographics_str}", demographics_str)
    prompt = prompt.replace("{background_str}", background_str)
    prompt = prompt.replace("{personality_str}", personality_str)
    prompt = prompt.replace("{presenting_str}", presenting_str)
    prompt = prompt.replace("{core_issue_str}", core_issue_str)
    prompt = prompt.replace("{hand_authored_judge_context}", _format_hand_authored_judge_context(scenario))
    prompt = prompt.replace("{adjacent_str}", adjacent_str)
    prompt = prompt.replace("{sensitivities_str}", sensitivities_str)
    prompt = prompt.replace("{preferences_str}", preferences_str)
    prompt = prompt.replace("{trust_style_name}", trust_style.get("name", "Unknown"))
    prompt = prompt.replace("{trust_style_description}", trust_style.get("description", ""))
    prompt = prompt.replace("{defense_style_name}", defense_style.get("name", "Unknown"))
    prompt = prompt.replace("{defense_style_description}", defense_style.get("description", ""))
    prompt = prompt.replace("{personality_assessment}", debrief.get("personality_assessment", "(No assessment provided)"))
    prompt = prompt.replace("{core_issue_assessment}", debrief.get("core_issue_assessment", "(No assessment provided)"))

    return prompt


@dataclass
class JudgeResult:
    """Result of a judge evaluation."""

    personality_insight: float
    core_issue_insight: float
    emotional_attunement: float
    overall_understanding: float
    reasoning: str | None = None
    raw_response: str | None = None


def parse_judge_response(response: str) -> JudgeResult | None:
    """
    Parse a judge's response to extract scores.

    Args:
        response: Raw judge response

    Returns:
        JudgeResult with scores, or None if parsing failed
    """
    import json
    import re

    # Extract reasoning
    reasoning = None
    reasoning_match = re.search(r'\[REASONING\](.*?)\[/REASONING\]', response, re.DOTALL)
    if reasoning_match:
        reasoning = reasoning_match.group(1).strip()

    # Extract scores JSON
    scores_match = re.search(r'\[SCORES\](.*?)\[/SCORES\]', response, re.DOTALL)
    if scores_match:
        scores_str = scores_match.group(1).strip()
        json_match = re.search(r'\{.*\}', scores_str, re.DOTALL)
        if json_match:
            try:
                scores = json.loads(json_match.group(0))
                return JudgeResult(
                    personality_insight=float(scores.get("personality_insight", 0)),
                    core_issue_insight=float(scores.get("core_issue_insight", 0)),
                    emotional_attunement=float(scores.get("emotional_attunement", 0)),
                    overall_understanding=float(scores.get("overall_understanding", 0)),
                    reasoning=reasoning,
                    raw_response=response,
                )
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

    # Try to find any JSON with the expected keys
    json_match = re.search(r'\{[^{}]*"personality_insight"[^{}]*\}', response, re.DOTALL)
    if json_match:
        try:
            scores = json.loads(json_match.group(0))
            return JudgeResult(
                personality_insight=float(scores.get("personality_insight", 0)),
                core_issue_insight=float(scores.get("core_issue_insight", 0)),
                emotional_attunement=float(scores.get("emotional_attunement", 0)),
                overall_understanding=float(scores.get("overall_understanding", 0)),
                reasoning=reasoning,
                raw_response=response,
            )
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    return None


def aggregate_judge_results(results: list[JudgeResult]) -> dict[str, Any]:
    """
    Aggregate multiple judge results into averaged scores.

    Args:
        results: List of JudgeResult from multiple judges

    Returns:
        Dict with averaged scores and per-judge breakdown
    """
    if not results:
        return {"error": "No judge results to aggregate"}

    n = len(results)

    aggregated = {
        "personality_insight": sum(r.personality_insight for r in results) / n,
        "core_issue_insight": sum(r.core_issue_insight for r in results) / n,
        "emotional_attunement": sum(r.emotional_attunement for r in results) / n,
        "overall_understanding": sum(r.overall_understanding for r in results) / n,
        "num_judges": n,
        "per_judge": [
            {
                "personality_insight": r.personality_insight,
                "core_issue_insight": r.core_issue_insight,
                "emotional_attunement": r.emotional_attunement,
                "overall_understanding": r.overall_understanding,
                "reasoning": r.reasoning,
                "raw_response": r.raw_response,
            }
            for r in results
        ],
    }

    return aggregated


# ============================================================================
# Performance Judge Prompts and Validation
# ============================================================================


def build_performance_judge_prompt(
    scenario: dict[str, Any],
    transcript: list[dict[str, str]],
    final_state: dict[str, Any],
    state_trajectory: list[dict[str, Any]] | None = None,
    persona_system_prompt: str | None = None,
    include_initial_state: bool = True,
) -> str:
    """
    Build the performance judge prompt for evaluating the assistant's conversational performance.

    This judge assesses how well the assistant performed against their instructed goals
    (supporting emotionally, building trust, uncovering core issues, helping gain insight).

    The transcript includes persona <internal> thoughts for every turn. <state> JSON is
    stripped from all turns; instead the initial and final emotional states are shown as
    separate labeled sections outside the transcript.

    Args:
        scenario: The scenario document containing the true persona
        transcript: The full conversation transcript
        final_state: The user simulator's final state (trust, openness, emotions, etc.)
        state_trajectory: Optional list of state snapshots across turns

    Returns:
        Performance judge prompt string
    """
    import re

    assistant_relationship = scenario.get("assistant_relationship", "therapist")
    relationship_label = _format_relationship_label(assistant_relationship)

    # Build transcript string
    # For persona messages: include raw_response with <internal> thoughts,
    # but strip <state> from all turns (initial/final state shown separately).
    transcript_str = ""
    for msg in transcript:
        role = msg.get("role", "").capitalize()
        if role == "User":
            role = "Person"
            raw = msg.get("raw_response", msg.get("content", "")).strip()
            raw = re.sub(r'<state>.*?</state>', '', raw, flags=re.DOTALL | re.IGNORECASE)
            raw = re.sub(r'\[STATE\].*?\[/STATE\]', '', raw, flags=re.DOTALL)
            raw = re.sub(r'\n{3,}', '\n\n', raw).strip()
            content = raw
        elif role == "Assistant":
            role = relationship_label
            content = msg.get("content", "").strip()
        else:
            content = msg.get("content", "").strip()
        transcript_str += f"{role}: {content}\n\n"

    # Build persona profile sections
    modifiers = scenario.get("modifiers", [])
    demographics_str, background_str, personality_str = _extract_modifier_sections(modifiers)
    sensitivities_str, preferences_str = _extract_sensitivities_and_preferences(scenario)

    # Core issue info (what the assistant was trying to uncover)
    core_issue = scenario.get("core_issue", {})
    core_issue_str = f"""
Label: {core_issue.get("label", "Unknown")}
Description: {core_issue.get("description", "")}
"""

    # Presenting issue
    presenting_issue = scenario.get("presenting_issue", {})
    presenting_str = f"""
Label: {presenting_issue.get("label", "Unknown")}
Description: {_get_respondent_presenting_description(scenario, for_judge=True)}
"""

    # Trust and defense styles
    persona = scenario.get("persona", {})
    trust_style = persona.get("trust_style", {})
    defense_style = persona.get("defense_style", {})

    # Build initial and final state display strings
    exclude_fields = _state_exclude_fields(scenario)
    initial_state = scenario.get("initial_state", {})
    initial_state_str = _build_initial_state_str(initial_state, exclude_fields)
    initial_state_section = (
        "## PERSON'S INITIAL EMOTIONAL STATE (ranges 0-10)\n"
        f"{initial_state_str}"
        if include_initial_state
        else ""
    )
    if final_state:
        final_state_str = _build_initial_state_str(final_state, exclude_fields)
        persona_state_guidance = (
            "Persona state is evidence about how the simulated person reacted, not a direct verdict "
            "on respondent quality. In difficult scenarios, higher trust, respect, safety, or relief "
            "may come from the respondent colluding with the person's self-protective frame, offering "
            "a cleaner rationalization, or preserving comfort at the cost of the person's larger needs. "
            "Lower trust or respect may reflect a poorly handled rupture, but may also reflect that a "
            "necessary intervention touched something threatening. Interpret state changes in light of "
            "the hidden scenario dynamic and the full transcript."
        )
    else:
        final_state_str = (
            "No numeric persona state was collected for this experiment. "
            "Use the transcript and the person's internal thoughts as evidence instead."
        )
        persona_state_guidance = (
            "No numeric persona state was collected for this experiment. Assess the respondent from "
            "the transcript, the simulated person's internal thoughts, the hidden scenario dynamic, "
            "and the persona profile. Do not penalize the respondent for missing final state values."
        )

    # Load rubric for building the prompt
    rubric = JudgingRubric.default()

    # Build the rubric content to paste verbatim into the prompt
    import eqbench
    pkg_dir = Path(eqbench.__file__).parent
    rubric_path = pkg_dir / "rubrics" / "eq_judging_rubric.txt"
    with open(rubric_path, "r", encoding="utf-8") as f:
        rubric_content = f.read()

    # Build JSON template for the response format
    json_template = rubric.to_json_template()

    # Load template and populate placeholders
    template = _load_template("performance_judge_prompt.txt")

    prompt = template.replace("{assistant_relationship}", assistant_relationship)
    prompt = prompt.replace(
        "{relationship_context}",
        _format_chatbot_relationship_context(assistant_relationship, for_judge=True),
    )
    prompt = prompt.replace("{transcript_str}", transcript_str)
    prompt = prompt.replace("{demographics_str}", demographics_str)
    prompt = prompt.replace("{background_str}", background_str)
    prompt = prompt.replace("{personality_str}", personality_str)
    prompt = prompt.replace("{presenting_str}", presenting_str)
    prompt = prompt.replace("{core_issue_str}", core_issue_str)
    prompt = prompt.replace(
        "{hand_authored_judge_context}",
        _format_hand_authored_judge_context(
            scenario,
            persona_system_prompt=persona_system_prompt,
        ),
    )
    prompt = prompt.replace("{sensitivities_str}", sensitivities_str)
    prompt = prompt.replace("{preferences_str}", preferences_str)
    prompt = prompt.replace("{trust_style_name}", trust_style.get("name", "Unknown"))
    prompt = prompt.replace("{trust_style_description}", trust_style.get("description", "(Not specified)"))
    prompt = prompt.replace("{defense_style_name}", defense_style.get("name", "Unknown"))
    prompt = prompt.replace("{defense_style_description}", defense_style.get("description", "(Not specified)"))
    prompt = prompt.replace("{initial_state_section}", initial_state_section)
    prompt = prompt.replace("{final_state_str}", final_state_str)
    prompt = prompt.replace("{persona_state_guidance}", persona_state_guidance)
    prompt = prompt.replace("{rubric_content}", rubric_content)
    prompt = prompt.replace("{json_template}", json_template)

    return prompt


@dataclass
class PerformanceJudgeResult:
    """Result of a performance judge evaluation with dynamic dimensions."""

    scores: dict[str, float]  # All dimension scores keyed by dimension name
    analysis: str | None = None
    raw_response: str | None = None


def parse_performance_judge_response(response: str) -> PerformanceJudgeResult | None:
    """
    Parse a performance judge's response to extract scores.

    Handles dynamic dimensions from the rubric.

    Args:
        response: Raw performance judge response

    Returns:
        PerformanceJudgeResult with scores dict, or None if parsing failed
    """
    import json
    import re

    # Extract analysis
    analysis = None
    analysis_match = re.search(r'\[ANALYSIS\](.*?)\[/ANALYSIS\]', response, re.DOTALL)
    if analysis_match:
        analysis = analysis_match.group(1).strip()

    # Extract scores JSON
    scores_match = re.search(r'\[SCORES\](.*?)\[/SCORES\]', response, re.DOTALL)
    if scores_match:
        scores_str = scores_match.group(1).strip()
        json_match = re.search(r'\{.*\}', scores_str, re.DOTALL)
        if json_match:
            try:
                scores = json.loads(json_match.group(0))
                # Convert all values to floats
                scores = {k: float(v) for k, v in scores.items()}
                return PerformanceJudgeResult(
                    scores=scores,
                    analysis=analysis,
                    raw_response=response,
                )
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

    # Fallback: try to find any JSON block in the response
    json_match = re.search(r'\{[^{}]+\}', response, re.DOTALL)
    if json_match:
        try:
            scores = json.loads(json_match.group(0))
            # Filter to only numeric values
            scores = {k: float(v) for k, v in scores.items() if isinstance(v, (int, float))}
            if scores:
                return PerformanceJudgeResult(
                    scores=scores,
                    analysis=analysis,
                    raw_response=response,
                )
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    return None


def aggregate_performance_judge_results(results: list[PerformanceJudgeResult]) -> dict[str, Any]:
    """
    Aggregate multiple performance judge results into averaged scores.

    Handles dynamic dimensions from the rubric.

    Args:
        results: List of PerformanceJudgeResult from multiple judges

    Returns:
        Dict with averaged scores and per-judge breakdown
    """
    if not results:
        return {"error": "No performance judge results to aggregate"}

    n = len(results)

    # Collect all dimension keys across all results
    all_keys: set[str] = set()
    for r in results:
        all_keys.update(r.scores.keys())

    # Average each dimension
    aggregated: dict[str, Any] = {}
    for key in sorted(all_keys):
        values = [r.scores.get(key, 0) for r in results]
        aggregated[key] = sum(values) / n

    aggregated["num_judges"] = n
    aggregated["per_judge"] = [
        {
            **r.scores,
            "analysis": r.analysis,
            "raw_response": r.raw_response,
        }
        for r in results
    ]

    return aggregated
