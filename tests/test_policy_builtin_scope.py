from sira.sandbox import check_mcp_policy_ast


def test_unavailable_builtin_is_rejected_before_dispatch():
    source = "def run_policy(mcp, params):\n    return [type(i) for i in params]"
    assert not check_mcp_policy_ast(source, allowed_tools=[])["compliant"]


def test_policy_may_shadow_builtin_names():
    source = "def type(x):\n    return x\ndef run_policy(mcp, params):\n    return type(params)"
    assert check_mcp_policy_ast(source, allowed_tools=[])["compliant"]
