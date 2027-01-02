"""resolve_ref $template rendering semantics.

Convention sources (docs/design/loom-workflow-ir-design-20261212.md §6.3):
`{{path}}` interpolation over the `state.` and `inputs.` namespaces; the
existing resolver merges inputs+state into one lookup context, trims whitespace
around the path, renders a missing key as "" and stringifies non-strings with
str(). Outputs/node outputs are referenced via $node, not a template namespace.
"""
from loom.workflow.values import resolve_ref


def render(template, *, state=None, inputs=None, outputs=None):
    return resolve_ref({"$template": template}, state=state or {},
                       inputs=inputs, outputs=outputs)


def test_template_single_state_placeholder():
    assert render("analyze {{state.topic}}", state={"topic": "world"}) == "analyze world"


def test_template_multiple_placeholders():
    assert render("{{state.a}} and {{state.b}}", state={"a": 1, "b": 2}) == "1 and 2"


def test_template_whitespace_around_path_is_trimmed():
    assert render("{{ state.topic }}", state={"topic": "world"}) == "world"


def test_template_inputs_namespace():
    assert render("limit {{inputs.limit}}", inputs={"limit": 20}) == "limit 20"


def test_template_state_and_inputs_namespaces_together():
    assert render("analyze {{state.topic}}, limit {{inputs.limit}}",
                  state={"topic": "world"}, inputs={"limit": 20}) == "analyze world, limit 20"


def test_template_bare_key_uses_merged_context():
    assert render("{{topic}}", state={"topic": "world"}) == "world"
    assert render("{{limit}}", inputs={"limit": 20}) == "20"


def test_template_missing_key_renders_empty():
    assert render("x{{state.absent}}y", state={}) == "xy"
    assert render("{{inputs.absent}}", inputs={}) == ""


def test_template_non_string_values_are_stringified():
    assert render("{{state.n}}", state={"n": 3}) == "3"
    assert render("{{state.flag}}", state={"flag": True}) == "True"
    assert render("{{state.obj}}", state={"obj": {"k": "v"}}) == str({"k": "v"})


def test_template_plain_text_without_placeholders_unchanged():
    assert render("no placeholders here") == "no placeholders here"
    assert render("") == ""


def test_template_single_braces_are_literal():
    assert render("{not a placeholder}") == "{not a placeholder}"
    assert render("a { b } c") == "a { b } c"
    assert render("{{unclosed") == "{{unclosed"


def test_template_outputs_are_not_a_template_namespace():
    # Node outputs are referenced via $node (design §6.3); there is no documented
    # outputs./node. template namespace, so such placeholders resolve as missing.
    assert render("{{outputs.x}}", outputs={"x": {"v": 1}}) == ""
    assert render("{{node.x}}", outputs={"x": {"v": 1}}) == ""


def test_template_state_prefix_strips_only_once():
    # A state key literally named "inputs.foo" must survive a single state. strip.
    assert render("{{state.inputs.foo}}", state={"inputs.foo": "ok"}) == "ok"


# --- {{path | json}} filter (design §6.3) -------------------------------------
# Convention (stated, pinned here): the filter JSON-serializes the resolved value
# with json.dumps(value, ensure_ascii=False, sort_keys=True); it replaces the
# default str() stringify for that placeholder. Only `json` is a known filter;
# any other filter name raises ValueError (explicit, not silently swallowed).
import json

import pytest


def test_json_filter_serializes_dict():
    assert render("{{state.obj | json}}", state={"obj": {"b": 2, "a": 1}}) == '{"a": 1, "b": 2}'


def test_json_filter_nested_structure():
    val = {"a": [1, {"x": True}], "n": None}
    assert render("{{state.obj | json}}", state={"obj": val}) == json.dumps(val, ensure_ascii=False, sort_keys=True)


def test_json_filter_non_string_scalars():
    assert render("{{state.n | json}}", state={"n": 3}) == "3"
    assert render("{{state.flag | json}}", state={"flag": True}) == "true"
    assert render("{{state.none | json}}", state={"none": None}) == "null"


def test_json_filter_non_ascii_kept_readable():
    # ensure_ascii=False: Chinese stays readable rather than \uXXXX escapes.
    assert render("{{state.topic | json}}", state={"topic": "世界"}) == '"世界"'


def test_json_filter_missing_key_serializes_empty_default():
    # Missing key resolves to "" (existing convention), then the filter applies
    # uniformly to that value: json.dumps("") == '""'.
    assert render("{{state.absent | json}}") == '""'


def test_json_filter_with_inputs_namespace():
    assert render("{{inputs.obj | json}}", inputs={"obj": {"k": "v"}}) == '{"k": "v"}'


def test_json_filter_whitespace_trimmed():
    assert render("{{  state.obj  |  json  }}", state={"obj": {"a": 1}}) == '{"a": 1}'


def test_no_filter_keeps_str_stringify():
    # Without a filter the existing str() behavior is unchanged (Python repr).
    assert render("{{state.obj}}", state={"obj": {"a": 1}}) == "{'a': 1}"


def test_unknown_filter_raises():
    with pytest.raises(ValueError, match="unknown template filter"):
        render("{{state.obj | bogus}}", state={"obj": {"a": 1}})


def test_multiple_filters_rejected():
    with pytest.raises(ValueError, match="unknown template filter"):
        render("{{state.obj | json | extra}}", state={"obj": {"a": 1}})


def test_json_filter_sort_keys_deterministic():
    val = {"z": 1, "a": 2, "m": 3}
    assert render("{{state.obj | json}}", state={"obj": val}) == '{"a": 2, "m": 3, "z": 1}'


# --- literal-brace escaping ---------------------------------------------------
# Convention (stated, pinned here): a backslash escapes the two delimiters and
# itself — \{{ -> {{, \}} -> }}, \\ -> \. Only these three are escapes; any other
# backslash stays literal. Escaped delimiters are emitted verbatim and never
# re-interpolated. No escape convention was promised by design §6.3; this is the
# minimal addition that does not conflict with {{path}} / {{path | json}}.


def test_escape_open_brace_literal():
    assert render(r"\{{") == "{{"


def test_escape_close_brace_literal():
    assert render(r"\}}") == "}}"


def test_escaped_placeholder_not_substituted():
    assert render(r"\{{state.x}}", state={"x": "VAL"}) == "{{state.x}}"


def test_escaped_backslash_then_placeholder():
    assert render(r"\\{{state.x}}", state={"x": "VAL"}) == "\\VAL"


def test_escaped_backslash_literal():
    assert render(r"\\") == "\\"


def test_unescaped_placeholder_unchanged():
    assert render("{{state.x}}", state={"x": "VAL"}) == "VAL"


def test_escape_mixed_with_json_filter():
    assert render(r"literal \{{ and {{state.obj | json}}", state={"obj": {"a": 1}}) == 'literal {{ and {"a": 1}'


def test_escape_with_missing_key():
    assert render(r"\{{ {{state.absent}}") == "{{ "


def test_lone_backslash_non_special_literal():
    assert render(r"\n \x") == "\\n \\x"


def test_escape_plain_text_unchanged():
    assert render("no braces here") == "no braces here"


# --- inputs. namespace is run-level inputs (characterization) -----------------
# Design §6.1/§6.3: `inputs.` is the run-level input contract (written into state
# at run start), NOT a node's sibling mapped inputs. These pin the documented
# behavior so the doc clarification stays honest (no code change in this PR).


def test_inputs_namespace_resolves_run_level_inputs():
    assert render("{{inputs.limit}}", inputs={"limit": 99}) == "99"


def test_inputs_namespace_missing_renders_empty():
    assert render("{{inputs.absent}}", inputs={"limit": 99}) == ""


def test_inputs_and_state_equivalent_for_run_level_field():
    # Run-level inputs are written into state (§6.1), so both namespaces agree.
    assert render("{{inputs.limit}}/{{state.limit}}", inputs={"limit": 99}, state={"limit": 99}) == "99/99"
