import pytest

from agent.tools import ToolError, build_default_registry


@pytest.fixture
def registry():
    return build_default_registry()


def test_current_time_tool_returns_nonempty_string(registry):
    result = registry.invoke("current_time", {})
    assert isinstance(result, str) and result


def test_calculator_tool_evaluates_expression(registry):
    assert registry.invoke("calculator", {"expression": "2 + 2"}) == "4"


def test_calculator_tool_rejects_non_arithmetic_input(registry):
    with pytest.raises(ToolError):
        registry.invoke("calculator", {"expression": "__import__('os').system('echo hi')"})


def test_calculator_tool_rejects_missing_expression(registry):
    with pytest.raises(ToolError):
        registry.invoke("calculator", {})


def test_invoking_unknown_tool_raises(registry):
    with pytest.raises(ToolError):
        registry.invoke("does_not_exist", {})


def test_specs_include_both_default_tools(registry):
    names = {spec.name for spec in registry.specs()}
    assert names == {"current_time", "calculator"}
