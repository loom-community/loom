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
