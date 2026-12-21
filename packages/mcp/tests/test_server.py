from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from community_llm_mcp.client import ExemplumLabAPIError, ExemplumLabClient
from community_llm_mcp.server import (
    McpServer,
    build_parser,
    create_http_server,
    run_stdio,
)


def handler_returning(payload: dict[str, Any]):
    def handler(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        return httpx.Response(200, json=payload)

    return handler


def make_server(content_root: Path, handler) -> McpServer:
    client = ExemplumLabClient(
        "http://test.local",
        transport=httpx.MockTransport(handler),
    )
    return McpServer(client, content_root=content_root)


def test_tool_list_has_v3_reads_and_no_write_tools(tmp_path: Path) -> None:
    server = make_server(tmp_path, handler_returning({"items": [], "total": 0}))
    listed = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert listed is not None
    names = [t["name"] for t in listed["result"]["tools"]]
    assert "list_packs" in names
    assert "get_pack_cases" in names
    assert "search" in names
    assert "create_submission" not in names
    assert "submit_submission" not in names
    assert "list_my_submissions" not in names
    assert "get_submission" not in names
    assert "recommend_models" not in names
    for required in (
        "list_tasks",
        "get_task",
        "list_models",
        "get_model",
        "get_model_runs",
        "list_packs",
        "get_pack",
        "get_pack_cases",
        "get_pack_case",
        "list_training_packs",
        "get_training_pack",
        "list_recipes",
        "get_recipe",
        "get_recipe_manifest",
        "list_suites",
        "get_leaderboard",
        "search",
        "get_agent_manifest",
    ):
        assert required in names


def test_tool_schemas_use_closed_objects_and_required_args(tmp_path: Path) -> None:
    server = make_server(tmp_path, handler_returning({"items": []}))
    listed = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert listed is not None
    tools = {tool["name"]: tool for tool in listed["result"]["tools"]}
    for tool in tools.values():
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
    assert tools["get_pack"]["inputSchema"]["required"] == ["pack_id", "version"]
    assert tools["get_pack_cases"]["inputSchema"]["required"] == ["pack_id", "version"]
    assert tools["get_pack_case"]["inputSchema"]["required"] == [
        "pack_id",
        "version",
        "case_id",
    ]
    assert tools["get_leaderboard"]["inputSchema"]["required"] == ["suite_id"]
    assert tools["search"]["inputSchema"]["required"] == ["q"]
    assert tools["get_model_runs"]["inputSchema"]["required"] == ["slug"]
    assert tools["get_task"]["inputSchema"]["required"] == ["task_id"]
    assert tools["get_model"]["inputSchema"]["required"] == ["slug"]
    assert tools["get_recipe"]["inputSchema"]["required"] == ["recipe_id"]
    assert tools["get_recipe_manifest"]["inputSchema"]["required"] == ["recipe_id"]
    assert tools["get_training_pack"]["inputSchema"]["required"] == ["pack_id"]


def test_read_tools_call_v3_paths_and_forward_query(tmp_path: Path) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        assert "authorization" not in request.headers
        return httpx.Response(
            200,
            json={"items": [{"state": "self_reported", "source": "community_pr"}]},
        )

    server = make_server(tmp_path, handler)
    response = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "get_pack_cases",
                "arguments": {
                    "pack_id": "agent-ops",
                    "version": "2027-02",
                    "limit": 50,
                    "cursor": "abc",
                },
            },
        }
    )
    assert response is not None
    assert response["result"]["isError"] is False
    assert seen and "/v1/packs/agent-ops/2027-02/cases" in seen[0]
    assert "limit=50" in seen[0] and "cursor=abc" in seen[0]
    assert "community_pr" in response["result"]["content"][0]["text"]


def test_all_read_tools_hit_v3_routes_and_preserve_provenance(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert "authorization" not in request.headers
        return httpx.Response(
            200,
            json={
                "state": "verified",
                "source": "platform",
                "items": [{"state": "self_reported", "source": "community_pr"}],
            },
        )

    server = make_server(tmp_path, handler)
    cases: list[tuple[str, dict[str, Any], str, dict[str, list[str]]]] = [
        (
            "list_tasks",
            {
                "q": "ops",
                "family": "operations",
                "has_training_pack": True,
                "has_models": False,
                "limit": 10,
                "cursor": "c1",
            },
            "/v1/tasks",
            {
                "q": ["ops"],
                "family": ["operations"],
                "has_training_pack": ["true"],
                "has_models": ["false"],
                "limit": ["10"],
                "cursor": ["c1"],
            },
        ),
        ("get_task", {"task_id": "api-integration"}, "/v1/tasks/api-integration", {}),
        (
            "list_models",
            {
                "q": "granite",
                "kind": "base",
                "family": "granite",
                "provider": "ibm",
                "license": "apache-2.0",
                "runtime": "vllm",
                "quantization": "awq",
                "max_vram_gb": 8,
                "size": "mid",
                "include_variants": True,
                "limit": 25,
                "cursor": "m1",
            },
            "/v1/models",
            {
                "q": ["granite"],
                "kind": ["base"],
                "family": ["granite"],
                "provider": ["ibm"],
                "license": ["apache-2.0"],
                "runtime": ["vllm"],
                "quantization": ["awq"],
                "max_vram_gb": ["8"],
                "size": ["mid"],
                "include_variants": ["true"],
                "limit": ["25"],
                "cursor": ["m1"],
            },
        ),
        ("get_model", {"slug": "granite-4.1-3b"}, "/v1/models/granite-4.1-3b", {}),
        (
            "get_model_runs",
            {
                "slug": "granite-4.1-3b",
                "pack_id": "agent-ops",
                "profile_id": "vllm-default",
                "status": "completed",
                "split": "dev",
                "limit": 5,
                "cursor": "r1",
            },
            "/v1/models/granite-4.1-3b/runs",
            {
                "pack_id": ["agent-ops"],
                "profile_id": ["vllm-default"],
                "status": ["completed"],
                "split": ["dev"],
                "limit": ["5"],
                "cursor": ["r1"],
            },
        ),
        (
            "list_packs",
            {
                "q": "agent",
                "task_id": "api-integration",
                "family": "operations",
                "category": "tool-use",
                "provenance_policy": "synthetic",
                "all_versions": True,
                "limit": 20,
                "cursor": "p1",
            },
            "/v1/packs",
            {
                "q": ["agent"],
                "task_id": ["api-integration"],
                "family": ["operations"],
                "category": ["tool-use"],
                "provenance_policy": ["synthetic"],
                "all_versions": ["true"],
                "limit": ["20"],
                "cursor": ["p1"],
            },
        ),
        (
            "get_pack",
            {"pack_id": "agent-ops", "version": "2027-02"},
            "/v1/packs/agent-ops/2027-02",
            {},
        ),
        (
            "get_pack_cases",
            {
                "pack_id": "agent-ops",
                "version": "2027-02",
                "q": "deploy",
                "category": "tool-use",
                "difficulty": "medium",
                "provenance_kind": "synthetic",
                "task_id": "api-integration",
                "limit": 50,
                "cursor": "abc",
            },
            "/v1/packs/agent-ops/2027-02/cases",
            {
                "q": ["deploy"],
                "category": ["tool-use"],
                "difficulty": ["medium"],
                "provenance_kind": ["synthetic"],
                "task_id": ["api-integration"],
                "limit": ["50"],
                "cursor": ["abc"],
            },
        ),
        (
            "get_pack_case",
            {"pack_id": "agent-ops", "version": "2027-02", "case_id": "case-1"},
            "/v1/packs/agent-ops/2027-02/cases/case-1",
            {},
        ),
        (
            "list_training_packs",
            {
                "q": "agent",
                "task_id": "api-integration",
                "tier": "community",
                "publisher": "ExemplumLab",
                "license": "apache-2.0",
                "provenance": "synthetic",
                "limit": 15,
                "cursor": "t1",
            },
            "/v1/training-packs",
            {
                "q": ["agent"],
                "task_id": ["api-integration"],
                "tier": ["community"],
                "publisher": ["ExemplumLab"],
                "license": ["apache-2.0"],
                "provenance": ["synthetic"],
                "limit": ["15"],
                "cursor": ["t1"],
            },
        ),
        (
            "get_training_pack",
            {"pack_id": "agent-tool-use-basics", "version": "2027-02"},
            "/v1/training-packs/agent-tool-use-basics",
            {"version": ["2027-02"]},
        ),
        (
            "list_recipes",
            {
                "q": "lora",
                "method": "qlora",
                "task_id": "api-integration",
                "bundle_id": "ops",
                "license": "apache-2.0",
                "limit": 12,
                "cursor": "rc1",
            },
            "/v1/recipes",
            {
                "q": ["lora"],
                "method": ["qlora"],
                "task_id": ["api-integration"],
                "bundle_id": ["ops"],
                "license": ["apache-2.0"],
                "limit": ["12"],
                "cursor": ["rc1"],
            },
        ),
        ("get_recipe", {"recipe_id": "recipe-1"}, "/v1/recipes/recipe-1", {}),
        (
            "get_recipe_manifest",
            {"recipe_id": "recipe-1"},
            "/v1/recipes/recipe-1/manifest",
            {},
        ),
        ("list_suites", {}, "/v1/suites", {}),
        (
            "get_leaderboard",
            {
                "suite_id": "leaderboard-4",
                "version": "2027-03",
                "q": "granite",
                "family": "granite",
                "license": "apache-2.0",
                "runtime": "vllm",
                "quantization": "awq",
                "max_vram_gb": 8.5,
                "size": "mid",
                "sort": "p50",
                "limit": 10,
                "cursor": "lb1",
            },
            "/v1/leaderboards/leaderboard-4",
            {
                "version": ["2027-03"],
                "q": ["granite"],
                "family": ["granite"],
                "license": ["apache-2.0"],
                "runtime": ["vllm"],
                "quantization": ["awq"],
                "max_vram_gb": ["8.5"],
                "size": ["mid"],
                "sort": ["p50"],
                "limit": ["10"],
                "cursor": ["lb1"],
            },
        ),
        (
            "search",
            {"q": "log parsing", "types": "task,pack", "limit": 5},
            "/v1/search",
            {"q": ["log parsing"], "types": ["task,pack"], "limit": ["5"]},
        ),
        ("get_agent_manifest", {}, "/v1/agent", {}),
    ]
    for index, (name, arguments, expected_path, expected_query) in enumerate(cases, start=10):
        response = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": index,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        assert response is not None
        assert response["result"]["isError"] is False, (name, response)
        request = requests[-1]
        parsed = urlparse(str(request.url))
        assert parsed.path == expected_path, name
        assert parse_qs(parsed.query) == expected_query, name
        assert "/v1/index" not in str(request.url)
        text = response["result"]["content"][0]["text"]
        assert '"state": "verified"' in text
        assert '"source": "platform"' in text
        assert "community_pr" in text


def test_argument_validation_rejects_unknown_missing_and_invalid_arguments(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("invalid arguments must not trigger an API request")

    server = make_server(tmp_path, handler)
    cases = [
        ("list_tasks", {"bogus": 1}),
        ("get_pack", {"pack_id": "agent-ops"}),
        ("get_leaderboard", {"suite_id": "leaderboard-4", "sort": "nope"}),
        ("get_pack_cases", {"pack_id": "agent-ops", "version": "2027-02", "limit": 0}),
        ("get_task", {"task_id": ""}),
    ]
    for index, (name, arguments) in enumerate(cases, start=1):
        response = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": index,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        assert response is not None
        assert response["result"]["isError"] is True


def test_initialize_ping_and_stdio_loop(tmp_path: Path) -> None:
    server = make_server(tmp_path, handler_returning({}))
    init = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        }
    )
    assert init is not None
    result = init["result"]
    assert result["protocolVersion"] == "2025-06-18"
    assert result["serverInfo"]["name"] == "exemplumlab"
    assert "tools" in result["capabilities"]
    assert "resources" in result["capabilities"]
    assert "prompts" in result["capabilities"]
    assert "https://github.com/ExemplumLab/packs" in result["instructions"]
    assert "api key" not in result["instructions"].lower()
    assert "EXEMPLUMLAB_API_KEY" not in result["instructions"]

    ping = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping == {"jsonrpc": "2.0", "id": 2, "result": {}}

    source = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        + "\n"
    )
    target = io.StringIO()
    assert run_stdio(server, source, target) == 0
    lines = target.getvalue().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["result"] == {}


def test_resources_and_prompts(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "run-format.md").write_text("# Run format\n")
    (tmp_path / "CONTRIBUTING.md").write_text("# Contributing\n")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "task-1", "task": {"id": "task-1"}})

    server = make_server(tmp_path, handler)
    resources = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "resources/list"})
    assert resources is not None
    uris = {item["uri"] for item in resources["result"]["resources"]}
    assert "exemplumlab://docs/run-format" in uris
    assert "exemplumlab://docs/contributing" in uris
    assert not any("sealed" in item["uri"] for item in resources["result"]["resources"])

    read = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "resources/read",
            "params": {"uri": "exemplumlab://docs/contributing"},
        }
    )
    assert read is not None
    assert "Contributing" in read["result"]["contents"][0]["text"]

    templates = server.handle_message(
        {"jsonrpc": "2.0", "id": 3, "method": "resources/templates/list"}
    )
    assert templates is not None
    template_uris = {item["uriTemplate"] for item in templates["result"]["resourceTemplates"]}
    assert "exemplumlab://tasks/{task_id}" in template_uris
    assert "exemplumlab://recipes/{recipe_id}" in template_uris

    task_resource = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "resources/read",
            "params": {"uri": "exemplumlab://tasks/task-1"},
        }
    )
    assert task_resource is not None
    assert "task-1" in task_resource["result"]["contents"][0]["text"]

    prompts = server.handle_message({"jsonrpc": "2.0", "id": 5, "method": "prompts/list"})
    assert prompts is not None
    prompt_names = [item["name"] for item in prompts["result"]["prompts"]]
    assert "find_model_for_task" in prompt_names
    assert "compare_models" in prompt_names
    assert "build_tuning_recipe" in prompt_names

    prompt = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "prompts/get",
            "params": {
                "name": "find_model_for_task",
                "arguments": {"task": "log analysis"},
            },
        }
    )
    assert prompt is not None
    text = prompt["result"]["messages"][0]["content"]["text"]
    assert "log analysis" in text
    assert "list_models" in text
    assert "recommend_models" not in text


def test_http_mode_rejects_foreign_origin_and_defaults_to_localhost(tmp_path: Path) -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.host == "127.0.0.1"
    assert defaults.port == 8765
    assert defaults.transport == "stdio"
    assert defaults.content_root == Path(".")
    assert not hasattr(defaults, "api_key")
    with pytest.raises(SystemExit):
        parser.parse_args(["--api-key", "secret"])

    server = make_server(tmp_path, handler_returning({"items": []}))
    httpd = create_http_server(server, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{httpd.server_port}/mcp"
        payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        with httpx.Client(timeout=5.0) as client:
            foreign = client.post(
                base,
                json=payload,
                headers={"Origin": "https://evil.example"},
            )
            assert foreign.status_code == 403
            localhost = client.post(
                base,
                json=payload,
                headers={"Origin": "http://localhost:3000"},
            )
            assert localhost.status_code == 200
            assert any(tool["name"] == "list_packs" for tool in localhost.json()["result"]["tools"])
            bare = client.post(base, json=payload)
            assert bare.status_code == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)

    explicit = create_http_server(server, port=0, allowed_origins={"https://contributor.example"})
    thread = threading.Thread(target=explicit.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{explicit.server_port}/mcp"
        with httpx.Client(timeout=5.0) as client:
            allowed = client.post(
                base,
                json={"jsonrpc": "2.0", "id": 2, "method": "ping"},
                headers={"Origin": "https://contributor.example"},
            )
            assert allowed.status_code == 200
            assert allowed.json()["result"] == {}
    finally:
        explicit.shutdown()
        explicit.server_close()
        thread.join(timeout=5)


def test_client_is_anonymous_and_rejects_legacy_index_paths(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert "authorization" not in request.headers
        return httpx.Response(200, json={"items": []})

    client = ExemplumLabClient(
        "http://test.local",
        transport=httpx.MockTransport(handler),
    )
    try:
        client.list_packs(limit=3, cursor="next")
        assert seen
        parsed = urlparse(str(seen[0].url))
        assert parsed.path == "/v1/packs"
        assert parse_qs(parsed.query) == {"limit": ["3"], "cursor": ["next"]}
        assert not hasattr(client, "post")
        assert not hasattr(client, "create_submission")
        assert not hasattr(client, "list_my_submissions")
        with pytest.raises(ValueError):
            client.get_v3("/v1/index")
        with pytest.raises(ValueError):
            client.get_v3("/v1/index/tasks")
        with pytest.raises(ValueError):
            client.get_v3("http://evil.example/v1/tasks")
        client.get_pack("agent/ops", "2027-02?x=1")
        assert urlparse(str(seen[-1].url)).path == "/v1/packs/agent%2Fops/2027-02%3Fx%3D1"
    finally:
        client.close()

    failure_client = ExemplumLabClient(
        "http://test.local",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(404, json={"detail": "unknown pack"})
        ),
    )
    try:
        with pytest.raises(ExemplumLabAPIError, match="unknown pack"):
            failure_client.get_pack("missing", "2027-01")
    finally:
        failure_client.close()
