from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import httpx
import pytest
from community_llm_mcp.client import ExemplumLabClient
from community_llm_mcp.server import McpServer

REPO_ROOT = Path(__file__).resolve().parents[3]


def make_server(content_root: Path) -> McpServer:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("local contribution tools must not call the public API")

    client = ExemplumLabClient(
        "http://test.local",
        transport=httpx.MockTransport(handler),
    )
    return McpServer(client, content_root=content_root)


def call_tool(
    server: McpServer,
    name: str,
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    response = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        }
    )
    assert response is not None
    return response["result"]


def tool_text(result: dict[str, Any]) -> str:
    return result["content"][0]["text"]


def tool_json(result: dict[str, Any]) -> dict[str, Any]:
    assert result["isError"] is False, result
    return json.loads(tool_text(result))


def run_payload(**extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "created_at": "2026-12-21T00:00:00Z",
        "partial": False,
        "pack": {
            "id": "agent-ops",
            "version": "2027-02",
            "cases_sha256": "0" * 64,
            "split": "dev",
        },
        "harness": {
            "version": "0.1.0",
            "environment": "agent_ops",
            "protocol_fingerprint": "0" * 64,
        },
        "model": {
            "slug": "granite-4.1-3b",
            "revision": "c0650403e44e78ec0262dab1c90914c65b196c4e",
            "quantization": "bf16",
        },
        "items": [
            {
                "id": "aops-001",
                "category": "tool-call",
                "pass": True,
                "latency_ms": 10,
                "steps": 1,
                "error": None,
                "failure_mode": "passed",
                "detail": "tool calls matched",
            }
        ],
        "summary": {
            "passed": 1,
            "total": 1,
            "p50_ms": 10,
            "by_category": {"tool-call": {"passed": 1, "total": 1}},
            "failure_modes": {"passed": 1},
        },
    }
    payload.update(extra)
    return payload


def test_contribution_tools_are_registered_with_closed_schemas(tmp_path: Path) -> None:
    server = make_server(tmp_path)
    listed = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert listed is not None
    tools = {tool["name"]: tool for tool in listed["result"]["tools"]}
    for name in ("validate_contribution", "scaffold_contribution", "get_contribution_guide"):
        assert name in tools
        assert tools[name]["inputSchema"]["additionalProperties"] is False
    kinds = {
        "eval_pack",
        "training_pack",
        "recipe",
        "model",
        "run",
        "withdrawal",
    }
    assert set(tools["validate_contribution"]["inputSchema"]["properties"]["kind"]["enum"]) == kinds
    assert tools["validate_contribution"]["inputSchema"]["required"] == ["kind", "path"]
    assert tools["scaffold_contribution"]["inputSchema"]["required"] == ["kind", "id"]
    assert set(tools["scaffold_contribution"]["inputSchema"]["properties"]["kind"]["enum"]) == kinds
    assert tools["get_contribution_guide"]["inputSchema"]["properties"] == {}
    for forbidden in ("create_submission", "submit_submission", "verify_run"):
        assert forbidden not in tools


def test_validate_contribution_rejects_root_escape(tmp_path: Path) -> None:
    root = tmp_path / "content"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    server = make_server(root)

    response = call_tool(
        server,
        "validate_contribution",
        {"kind": "run", "path": "../secret.txt"},
    )

    assert response["isError"] is True
    assert "content root" in tool_text(response).lower()


@pytest.mark.parametrize(
    "path",
    ["../secret.txt", "/etc/passwd", "tuning/evals/../../secret.txt", "models/../../secret.txt"],
)
def test_validate_contribution_rejects_absolute_and_traversal_paths(
    tmp_path: Path, path: str
) -> None:
    root = tmp_path / "content"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("secret")
    server = make_server(root)

    response = call_tool(server, "validate_contribution", {"kind": "run", "path": path})

    assert response["isError"] is True
    assert "content root" in tool_text(response).lower()


def test_validate_contribution_rejects_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "content"
    (root / "models").mkdir(parents=True)
    outside = tmp_path / "outside.yaml"
    outside.write_text("schema_version: 1\n")
    (root / "models" / "evil.yaml").symlink_to(outside)
    server = make_server(root)

    file_response = call_tool(
        server,
        "validate_contribution",
        {"kind": "model", "path": "models/evil.yaml"},
    )
    assert file_response["isError"] is True
    assert "content root" in tool_text(file_response).lower()

    outside_dir = tmp_path / "outside-dir"
    (outside_dir / "evals" / "demo" / "2027-02").mkdir(parents=True)
    (root / "tuning").mkdir()
    (root / "tuning" / "evals").symlink_to(outside_dir / "evals")
    dir_response = call_tool(
        server,
        "validate_contribution",
        {"kind": "eval_pack", "path": "tuning/evals/demo/2027-02"},
    )
    assert dir_response["isError"] is True
    assert "content root" in tool_text(dir_response).lower()


def test_validate_contribution_rejects_wrong_kind_prefix_and_missing_path(tmp_path: Path) -> None:
    root = tmp_path / "content"
    (root / "tuning" / "evals" / "demo" / "2027-02").mkdir(parents=True)
    server = make_server(root)

    wrong_kind = call_tool(
        server,
        "validate_contribution",
        {"kind": "model", "path": "tuning/evals/demo/2027-02"},
    )
    assert wrong_kind["isError"] is True
    assert "models" in tool_text(wrong_kind)

    missing = call_tool(
        server,
        "validate_contribution",
        {"kind": "model", "path": "models/missing.yaml"},
    )
    assert missing["isError"] is True
    assert "does not exist" in tool_text(missing).lower()


def test_validate_contribution_reports_invalid_run(tmp_path: Path) -> None:
    root = tmp_path / "content"
    run_path = root / "tuning" / "runs" / "agent-ops" / "2027-02" / "granite-4.1-3b" / "run.json"
    run_path.parent.mkdir(parents=True)
    run_path.write_text(json.dumps(run_payload(verified=True)))
    server = make_server(root)

    response = call_tool(
        server,
        "validate_contribution",
        {
            "kind": "run",
            "path": "tuning/runs/agent-ops/2027-02/granite-4.1-3b/run.json",
        },
    )

    report = tool_json(response)
    assert report["ok"] is False
    assert any("extra" in error.lower() for error in report["errors"])
    assert any("verified" in error for error in report["errors"])


def test_validate_contribution_reports_wrong_run_hash_and_sealed_content(tmp_path: Path) -> None:
    root = tmp_path / "content"
    run_path = root / "tuning" / "runs" / "agent-ops" / "2027-02" / "granite-4.1-3b" / "wrong.json"
    run_path.parent.mkdir(parents=True)
    payload = run_payload()
    payload["items"][0]["detail"] = "sealed holdout output"
    run_path.write_text(json.dumps(payload))
    server = make_server(root)

    response = call_tool(
        server,
        "validate_contribution",
        {"kind": "run", "path": "tuning/runs/agent-ops/2027-02/granite-4.1-3b/wrong.json"},
    )

    report = tool_json(response)
    assert report["ok"] is False
    assert any("sealed" in error.lower() for error in report["errors"])
    assert any(
        "hash" in error.lower() or "path must match" in error.lower() for error in report["errors"]
    )


def test_validate_contribution_reports_valid_model_and_eval_templates(tmp_path: Path) -> None:
    root = tmp_path / "content"
    root.mkdir()
    server = make_server(root)

    model_response = call_tool(server, "scaffold_contribution", {"kind": "model", "id": "demo-1b"})
    model_files = tool_json(model_response)["files"]
    for relative, content in model_files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    model_validation = tool_json(
        call_tool(
            server,
            "validate_contribution",
            {"kind": "model", "path": "models/demo-1b.yaml"},
        )
    )
    assert model_validation["ok"] is True
    assert model_validation["errors"] == []

    eval_response = call_tool(
        server,
        "scaffold_contribution",
        {"kind": "eval_pack", "id": "demo", "version": "2027-02"},
    )
    eval_files = tool_json(eval_response)["files"]
    for relative, content in eval_files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    eval_validation = tool_json(
        call_tool(
            server,
            "validate_contribution",
            {"kind": "eval_pack", "path": "tuning/evals/demo/2027-02"},
        )
    )
    assert eval_validation["ok"] is True
    assert eval_validation["errors"] == []


def test_training_pack_template_validates_with_catalog_and_schema(tmp_path: Path) -> None:
    root = tmp_path / "content"
    root.mkdir()
    shutil.copytree(REPO_ROOT / "tuning" / "catalog", root / "tuning" / "catalog")
    schema_dir = root / "tuning" / "schema"
    schema_dir.mkdir(parents=True)
    shutil.copy(
        REPO_ROOT / "tuning" / "schema" / "training-pack.schema.json",
        schema_dir / "training-pack.schema.json",
    )
    server = make_server(root)

    scaffold = tool_json(
        call_tool(
            server,
            "scaffold_contribution",
            {"kind": "training_pack", "id": "demo-pack", "version": "2027-02"},
        )
    )
    for relative, content in scaffold["files"].items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    validation = tool_json(
        call_tool(
            server,
            "validate_contribution",
            {"kind": "training_pack", "path": "tuning/training-packs/demo-pack/2027-02"},
        )
    )
    assert validation["ok"] is True, validation["errors"]


@pytest.mark.parametrize(
    ("kind", "contribution_id", "version", "expected_path"),
    [
        (
            "eval_pack",
            "demo",
            "2027-02",
            "tuning/evals/demo/2027-02/pack.yaml",
        ),
        (
            "training_pack",
            "demo-pack",
            "2027-02",
            "tuning/training-packs/demo-pack/2027-02/pack.yaml",
        ),
        (
            "recipe",
            "granite-4.1-3b/api-integration",
            "2027-02",
            "tuning/recipes/granite-4.1-3b/api-integration/2027-02/recipe.yaml",
        ),
        (
            "model",
            "demo-1b",
            None,
            "models/demo-1b.yaml",
        ),
        (
            "withdrawal",
            "demo-withdrawal",
            None,
            "tuning/withdrawals/demo-withdrawal.yaml",
        ),
    ],
)
def test_scaffold_contribution_returns_files_without_writing(
    tmp_path: Path,
    kind: str,
    contribution_id: str,
    version: str | None,
    expected_path: str,
) -> None:
    root = tmp_path / "content"
    root.mkdir()
    server = make_server(root)
    arguments: dict[str, Any] = {"kind": kind, "id": contribution_id}
    if version is not None:
        arguments["version"] = version

    response = call_tool(server, "scaffold_contribution", arguments)
    payload = tool_json(response)
    assert set(payload) == {"files"}
    files = payload["files"]
    assert expected_path in files
    content = files[expected_path]
    if expected_path.endswith(".json"):
        assert json.loads(content)["schema_version"] == 1
    else:
        assert "schema_version: 1" in content
    for relative in files:
        assert not relative.startswith("/")
        assert ".." not in relative.split("/")
        assert not (root / relative).exists()
    assert not any(root.iterdir())


def test_scaffold_run_uses_canonical_hash_filename_without_writing(tmp_path: Path) -> None:
    root = tmp_path / "content"
    root.mkdir()
    server = make_server(root)

    response = call_tool(
        server,
        "scaffold_contribution",
        {"kind": "run", "id": "agent-ops/granite-4.1-3b", "version": "2027-02"},
    )
    files = tool_json(response)["files"]
    assert len(files) == 1
    relative, content = next(iter(files.items()))
    prefix = "tuning/runs/agent-ops/2027-02/granite-4.1-3b/"
    assert relative.startswith(prefix)
    name = relative.removeprefix(prefix)
    assert len(name) == len("0" * 64 + ".json")
    assert name.endswith(".json")
    assert json.loads(content)["schema_version"] == 1
    assert not (root / relative).exists()
    assert not any(root.iterdir())


def test_scaffold_never_overwrites_existing_target(tmp_path: Path) -> None:
    root = tmp_path / "content"
    existing = root / "tuning" / "evals" / "demo" / "2027-02" / "pack.yaml"
    existing.parent.mkdir(parents=True)
    existing.write_text("original content\n")
    before = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
    server = make_server(root)

    response = call_tool(
        server,
        "scaffold_contribution",
        {"kind": "eval_pack", "id": "demo", "version": "2027-02"},
    )

    assert response["isError"] is True
    assert "already exists" in tool_text(response).lower()
    assert existing.read_text() == "original content\n"
    after = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
    assert after == before


def test_scaffold_existing_model_file_returns_conflict(tmp_path: Path) -> None:
    root = tmp_path / "content"
    existing = root / "models" / "demo-1b.yaml"
    existing.parent.mkdir(parents=True)
    existing.write_text("original model\n")
    server = make_server(root)

    response = call_tool(
        server,
        "scaffold_contribution",
        {"kind": "model", "id": "demo-1b"},
    )

    assert response["isError"] is True
    assert "already exists" in tool_text(response).lower()
    assert existing.read_text() == "original model\n"


@pytest.mark.parametrize(
    ("kind", "contribution_id", "version"),
    [
        ("eval_pack", "../escape", "2027-02"),
        ("eval_pack", "demo", "2027-2"),
        ("training_pack", "Bad_ID", "2027-02"),
        ("model", "Bad Slug", None),
        ("withdrawal", "../evil", None),
        ("recipe", "demo/../evil", "2027-02"),
    ],
)
def test_scaffold_rejects_invalid_id_and_version(
    tmp_path: Path,
    kind: str,
    contribution_id: str,
    version: str | None,
) -> None:
    root = tmp_path / "content"
    root.mkdir()
    server = make_server(root)
    arguments: dict[str, Any] = {"kind": kind, "id": contribution_id}
    if version is not None:
        arguments["version"] = version

    response = call_tool(server, "scaffold_contribution", arguments)

    assert response["isError"] is True
    assert not any(root.iterdir())


def test_scaffold_requires_version_for_versioned_kinds(tmp_path: Path) -> None:
    root = tmp_path / "content"
    root.mkdir()
    server = make_server(root)

    for kind, contribution_id in (
        ("eval_pack", "demo"),
        ("training_pack", "demo-pack"),
        ("recipe", "granite-4.1-3b/api-integration"),
        ("run", "agent-ops/granite-4.1-3b"),
    ):
        response = call_tool(
            server,
            "scaffold_contribution",
            {"kind": kind, "id": contribution_id},
        )
        assert response["isError"] is True
        assert "version" in tool_text(response).lower()


def test_get_contribution_guide_returns_pr_workflow_markdown(tmp_path: Path) -> None:
    server = make_server(tmp_path)

    response = call_tool(server, "get_contribution_guide")

    assert response["isError"] is False
    text = tool_text(response)
    lower = text.lower()
    assert "https://github.com/exemplumlab/packs" in lower
    assert "fork" in lower
    assert "git" in lower
    assert "gh" in lower
    assert "auth" in lower
    assert "validate_content.py" in text
    assert "check_pr_scope.py" in text
    assert "pytest" in text
    assert "- [ ]" in text
    assert "unverified" in lower
    assert "self_reported" in lower
    assert "admin" in lower
    assert "verif" in lower
    assert "sealed" in lower
