import pytest

from trax.agent_engine import TraxAgentEngine, _verify_outcome
from trax.attribution import classify_mcp_execution
from trax.mcp_protocol import MCPToolSpec


class Client:
    def __init__(self, replies):
        self.replies = replies
        self.calls = []

    def rpc(self, method, params):
        name = params["name"]
        self.calls.append(name)
        return {}, {"result": self.replies[name]}, 0


def test_initial_snapshot_uses_host_declared_readers():
    def tool(name, **kwargs):
        return MCPToolSpec(name, "", {}, **kwargs).to_mcp_dict()

    client = Client({"pressure": {"structuredContent": {"kPa": 12}}, "observe_scene": {"isError": True}})
    tools = [tool("pressure", read_only=True, initial_observation=True), tool("observe_scene"),
             tool("calibrate", initial_observation=True), tool("audit", read_only=True)]
    del tools[1]["annotations"]  # legacy descriptor
    obs = TraxAgentEngine._read_initial_observation(client, tools)
    assert client.calls == ["observe_scene", "pressure"]
    assert obs["pressure"] == {"kPa": 12}
    assert obs["observe_scene"]["status"] == "unavailable"


@pytest.mark.parametrize("tools,reply,expected", [
    ([], {}, None),
    (["verify_task"], {"structuredContent": {"passed": "false"}}, None),
    (["verify_task"], {"isError": True, "structuredContent": {"passed": True}}, None),
    (["verify_task"], {"structuredContent": {"passed": False}}, False),
    (["verify_task"], {"structuredContent": {"passed": True}}, True),
])
def test_only_independent_boolean_verdicts_drive_repairs(tools, reply, expected):
    result = _verify_outcome(Client({"verify_task": reply}), tools, "regulate_pressure")
    assert result["passed"] is (expected is True)
    attr = classify_mcp_execution(ast_check={"compliant": True}, proxy=None,
                                  verify_result=result, runtime_error=None)
    assert attr["auto_repair_eligible"] is (expected is False)
    if expected is None:
        assert attr["code"] == "verification_unavailable"
