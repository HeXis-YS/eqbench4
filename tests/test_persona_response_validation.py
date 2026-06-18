import json

from eqbench.core.prompts import (
    extract_dialogue_from_response,
    extract_internal_from_response,
    extract_state_from_response,
    validate_persona_response,
)
from eqbench.schema.persona import PersonaState


def _state_json() -> str:
    return json.dumps({name: 1 for name in PersonaState.field_names()})


def _response(dialogue: str = "I can say that out loud.") -> str:
    return f"""<internal>
I notice the assistant is pushing and I feel guarded.
</internal>

<state>
```json
{_state_json()}
```
</state>

<dialogue>
{dialogue}
</dialogue>"""


def test_extracts_strict_xml_persona_sections():
    response = _response()

    assert extract_internal_from_response(response).startswith("I notice")
    assert extract_state_from_response(response)["trusting"] == 1
    assert extract_dialogue_from_response(response) == "I can say that out loud."

    validation = validate_persona_response(response)
    assert validation.is_valid
    assert validation.internal.startswith("I notice")
    assert validation.dialogue == "I can say that out loud."


def test_malformed_dialogue_closing_tag_is_invalid():
    response = _response().replace("</dialogue>", "[/dialogue>")

    validation = validate_persona_response(response)

    assert not validation.is_valid
    assert "dialogue section" in validation.missing_fields


def test_missing_internal_is_invalid_even_with_dialogue_and_state():
    response = _response().replace("<internal>", "").replace("</internal>", "")

    validation = validate_persona_response(response)

    assert not validation.is_valid
    assert "internal section" in validation.missing_fields


def test_malformed_state_closing_tag_is_invalid():
    response = _response().replace("</state>", "[/state>")

    validation = validate_persona_response(response)

    assert not validation.is_valid
    assert "STATE section" in validation.missing_fields


def test_dialogue_with_leaked_control_tag_is_invalid():
    response = _response("Okay, I can say that. </internal>")

    validation = validate_persona_response(response)

    assert not validation.is_valid
    assert "dialogue contains leaked control tags" in validation.missing_fields


def test_legacy_square_bracket_format_is_retried_not_accepted():
    response = f"""[INTERNAL]
Private thought.
[/INTERNAL]

[STATE]
```json
{_state_json()}
```
[/STATE]

[DIALOGUE]
Visible text.
[/DIALOGUE]"""

    validation = validate_persona_response(response)

    assert not validation.is_valid
    assert "internal section" in validation.missing_fields
    assert "dialogue section" in validation.missing_fields
