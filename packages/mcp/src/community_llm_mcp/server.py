"""Public, read-only v3 analysis MCP server for ExemplumLab contributors."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from community_llm_protocol import FRAMEWORK_VERSION

from community_llm_mcp.client import ExemplumLabAPIError, ExemplumLabClient
from community_llm_mcp.contributions import (
    CONTRIBUTION_KINDS,
    ContributionError,
    get_contribution_guide,
    scaffold_contribution,
    validate_contribution,
)

LOGGER = logging.getLogger("exemplumlab.mcp")

LATEST_PROTOCOL_VERSION = "2026-07-28"
SUPPORTED_PROTOCOL_VERSIONS = {
    "2025-03-26",
    "2025-06-18",
    "2025-11-25",
    "2026-07-28",
}


def _schema(
    properties: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties or {},
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


def _pagination() -> dict[str, Any]:
    return {
        "limit": {
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "description": "Maximum number of items to return (1-100).",
        },
        "cursor": {
            "type": "string",
            "minLength": 1,
            "description": "Opaque next_cursor value from a previous page.",
        },
    }


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "list_tasks",
        "title": "List tasks",
        "description": (
            "List public v3 tasks with optional text/family filters and cursor pagination."
        ),
        "inputSchema": _schema(
            {
                "q": {"type": "string", "minLength": 1},
                "family": {"type": "string", "minLength": 1},
                "has_training_pack": {"type": "boolean"},
                "has_models": {"type": "boolean"},
                **_pagination(),
            }
        ),
    },
    {
        "name": "get_task",
        "title": "Get a task",
        "description": "Read one public v3 task definition and its linked packs.",
        "inputSchema": _schema({"task_id": {"type": "string", "minLength": 1}}, ["task_id"]),
    },
    {
        "name": "list_models",
        "title": "List models",
        "description": (
            "List public v3 model summaries with facet filters, VRAM constraints, and cursor "
            "pagination."
        ),
        "inputSchema": _schema(
            {
                "q": {"type": "string", "minLength": 1},
                "kind": {"type": "string", "minLength": 1},
                "family": {"type": "string", "minLength": 1},
                "provider": {"type": "string", "minLength": 1},
                "license": {"type": "string", "minLength": 1},
                "runtime": {"type": "string", "minLength": 1},
                "quantization": {"type": "string", "minLength": 1},
                "max_vram_gb": {"type": "number", "minimum": 0},
                "size": {"type": "string", "enum": ["small", "mid", "large"]},
                "include_variants": {"type": "boolean"},
                **_pagination(),
            }
        ),
    },
    {
        "name": "get_model",
        "title": "Get a model",
        "description": "Read public v3 metadata, profiles, and results for a model or variant.",
        "inputSchema": _schema({"slug": {"type": "string", "minLength": 1}}, ["slug"]),
    },
    {
        "name": "get_model_runs",
        "title": "List model runs",
        "description": (
            "List public v3 run records for a model with pack/profile/status/split filters and "
            "cursor pagination. Preserves verification state and source."
        ),
        "inputSchema": _schema(
            {
                "slug": {"type": "string", "minLength": 1},
                "pack_id": {"type": "string", "minLength": 1},
                "profile_id": {"type": "string", "minLength": 1},
                "status": {"type": "string", "minLength": 1},
                "split": {"type": "string", "minLength": 1},
                **_pagination(),
            },
            ["slug"],
        ),
    },
    {
        "name": "list_packs",
        "title": "List eval packs",
        "description": (
            "List public v3 eval pack versions with task/family/category filters, optional "
            "all_versions, and cursor pagination."
        ),
        "inputSchema": _schema(
            {
                "q": {"type": "string", "minLength": 1},
                "task_id": {"type": "string", "minLength": 1},
                "family": {"type": "string", "minLength": 1},
                "category": {"type": "string", "minLength": 1},
                "provenance_policy": {"type": "string", "minLength": 1},
                "all_versions": {"type": "boolean"},
                **_pagination(),
            }
        ),
    },
    {
        "name": "get_pack",
        "title": "Get an eval pack",
        "description": "Read one public v3 eval pack version with its metadata and lock fields.",
        "inputSchema": _schema(
            {
                "pack_id": {"type": "string", "minLength": 1},
                "version": {"type": "string", "minLength": 1},
            },
            ["pack_id", "version"],
        ),
    },
    {
        "name": "get_pack_cases",
        "title": "List eval pack cases",
        "description": (
            "List dev-split cases for a public v3 eval pack version with case filters and cursor "
            "pagination."
        ),
        "inputSchema": _schema(
            {
                "pack_id": {"type": "string", "minLength": 1},
                "version": {"type": "string", "minLength": 1},
                "q": {"type": "string", "minLength": 1},
                "category": {"type": "string", "minLength": 1},
                "difficulty": {"type": "string", "minLength": 1},
                "provenance_kind": {"type": "string", "minLength": 1},
                "task_id": {"type": "string", "minLength": 1},
                **_pagination(),
            },
            ["pack_id", "version"],
        ),
    },
    {
        "name": "get_pack_case",
        "title": "Get an eval pack case",
        "description": "Read one public dev-split case from a v3 eval pack version.",
        "inputSchema": _schema(
            {
                "pack_id": {"type": "string", "minLength": 1},
                "version": {"type": "string", "minLength": 1},
                "case_id": {"type": "string", "minLength": 1},
            },
            ["pack_id", "version", "case_id"],
        ),
    },
    {
        "name": "list_training_packs",
        "title": "List Training Packs",
        "description": (
            "List public v3 training packs with task/tier/publisher/license/provenance filters "
            "and cursor pagination."
        ),
        "inputSchema": _schema(
            {
                "q": {"type": "string", "minLength": 1},
                "task_id": {"type": "string", "minLength": 1},
                "tier": {"type": "string", "minLength": 1},
                "publisher": {"type": "string", "minLength": 1},
                "license": {"type": "string", "minLength": 1},
                "provenance": {"type": "string", "minLength": 1},
                **_pagination(),
            }
        ),
    },
    {
        "name": "get_training_pack",
        "title": "Get a Training Pack",
        "description": (
            "Read a public v3 training pack, optionally selecting a specific version, including "
            "dataset hashes and recipe defaults."
        ),
        "inputSchema": _schema(
            {
                "pack_id": {"type": "string", "minLength": 1},
                "version": {"type": "string", "minLength": 1},
            },
            ["pack_id"],
        ),
    },
    {
        "name": "list_recipes",
        "title": "List recipes",
        "description": (
            "List public v3 recipes with text/method/task/bundle/license filters and cursor "
            "pagination."
        ),
        "inputSchema": _schema(
            {
                "q": {"type": "string", "minLength": 1},
                "method": {"type": "string", "minLength": 1},
                "task_id": {"type": "string", "minLength": 1},
                "bundle_id": {"type": "string", "minLength": 1},
                "license": {"type": "string", "minLength": 1},
                **_pagination(),
            }
        ),
    },
    {
        "name": "get_recipe",
        "title": "Get a recipe",
        "description": "Read a public v3 recipe, its manifest reference, and YAML metadata.",
        "inputSchema": _schema({"recipe_id": {"type": "string", "minLength": 1}}, ["recipe_id"]),
    },
    {
        "name": "get_recipe_manifest",
        "title": "Get a recipe manifest",
        "description": "Read the deterministic manifest and SHA-256 for a public v3 recipe.",
        "inputSchema": _schema({"recipe_id": {"type": "string", "minLength": 1}}, ["recipe_id"]),
    },
    {
        "name": "list_suites",
        "title": "List suites",
        "description": "List public v3 curated suites used for leaderboards.",
        "inputSchema": _schema(),
    },
    {
        "name": "get_leaderboard",
        "title": "Get a leaderboard",
        "description": (
            "Read a public v3 suite leaderboard with version, facet, VRAM, sort, and cursor "
            "pagination options. Preserves verification state and source."
        ),
        "inputSchema": _schema(
            {
                "suite_id": {"type": "string", "minLength": 1},
                "version": {"type": "string", "minLength": 1},
                "q": {"type": "string", "minLength": 1},
                "family": {"type": "string", "minLength": 1},
                "license": {"type": "string", "minLength": 1},
                "runtime": {"type": "string", "minLength": 1},
                "quantization": {"type": "string", "minLength": 1},
                "max_vram_gb": {"type": "number", "minimum": 0},
                "size": {"type": "string", "enum": ["small", "mid", "large"]},
                "sort": {"type": "string", "enum": ["rate", "p50", "vram", "params"]},
                **_pagination(),
            },
            ["suite_id"],
        ),
    },
    {
        "name": "search",
        "title": "Search public content",
        "description": (
            "Search public v3 tasks, models, packs, recipes, training packs, and studies. "
            "Returns grouped hits preserving verification state and source."
        ),
        "inputSchema": _schema(
            {
                "q": {"type": "string", "minLength": 1, "maxLength": 200},
                "types": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Comma-separated type filter, e.g. task,model,pack,recipe.",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            ["q"],
        ),
    },
    {
        "name": "get_agent_manifest",
        "title": "Get the agent manifest",
        "description": "Read public v3 agent endpoints and optional x402 payment terms.",
        "inputSchema": _schema(),
    },
    {
        "name": "validate_contribution",
        "title": "Validate a contribution",
        "description": (
            "Validate a contribution path under the configured content root with the same "
            "validators as content CI. kind is one of eval_pack, training_pack, recipe, model, "
            "run, or withdrawal; path must be a relative POSIX path matching the kind prefix. "
            "Rejects absolute paths, traversal, and symlink escapes. Returns a JSON "
            "ValidationReport with ok, errors, and warnings."
        ),
        "inputSchema": _schema(
            {
                "kind": {
                    "type": "string",
                    "enum": list(CONTRIBUTION_KINDS),
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 500,
                    "description": (
                        "Relative POSIX path under the content root, e.g. "
                        "tuning/evals/<pack>/<version>."
                    ),
                },
            },
            ["kind", "path"],
        ),
    },
    {
        "name": "scaffold_contribution",
        "title": "Scaffold contribution files",
        "description": (
            "Return template files for a new eval_pack, training_pack, recipe, model, run, or "
            'withdrawal as {"files": {relative_path: content}} without writing to the content '
            "checkout. Validates id/version formats and returns an error if the target already "
            "exists. Recipe ids use <model>/<task>; run ids use <pack>/<model> with the pack "
            "version."
        ),
        "inputSchema": _schema(
            {
                "kind": {
                    "type": "string",
                    "enum": list(CONTRIBUTION_KINDS),
                },
                "id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 120,
                    "description": (
                        "Contribution id (slug, pack id, or <model>/<task> / <pack>/<model> "
                        "composite for recipe/run)."
                    ),
                },
                "version": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "description": "YYYY-MM version for versioned content.",
                },
            },
            ["kind", "id"],
        ),
    },
    {
        "name": "get_contribution_guide",
        "title": "Get the contribution guide",
        "description": (
            "Return concise markdown PR checklist, fork and PR steps, local validation "
            "commands, git/gh GitHub authentication instructions, and run verification policy."
        ),
        "inputSchema": _schema(),
    },
]

TOOL_READ_METHODS: dict[str, str] = {tool["name"]: tool["name"] for tool in TOOL_DEFINITIONS}
LOCAL_TOOL_NAMES: frozenset[str] = frozenset(
    {"validate_contribution", "scaffold_contribution", "get_contribution_guide"}
)

DOC_RESOURCES: dict[str, tuple[str, str, str]] = {
    "exemplumlab://docs/pack-format": (
        "pack-format.md",
        "Pack format",
        "Eval pack layout, metadata, cases, rubric, and version lock fields.",
    ),
    "exemplumlab://docs/pack-author": (
        "pack-author.md",
        "Pack authoring",
        "Guidance for authoring deterministic dev eval packs.",
    ),
    "exemplumlab://docs/pack-splits": (
        "pack-splits.md",
        "Pack splits",
        "Dev splits and sealed holdout commitments; never commit sealed content.",
    ),
    "exemplumlab://docs/run-format": (
        "run-format.md",
        "Run report format",
        "Strict RunFile format for community run reports and provenance fields.",
    ),
    "exemplumlab://docs/model-format": (
        "model-format.md",
        "Model metadata format",
        "Public model and serving-profile metadata fields and URL policy.",
    ),
    "exemplumlab://docs/contributing": (
        "CONTRIBUTING.md",
        "Contributing guide",
        "Fork, PR workflow, content lanes, validation commands, and review rules.",
    ),
}

RESOURCE_TEMPLATES: list[dict[str, Any]] = [
    {
        "uriTemplate": "exemplumlab://tasks/{task_id}",
        "name": "Task definition",
        "description": "Public v3 task definition and linked packs.",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "exemplumlab://models/{slug}",
        "name": "Model detail",
        "description": "Public v3 model metadata, profiles, and results.",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "exemplumlab://packs/{pack_id}/{version}",
        "name": "Eval pack detail",
        "description": "Public v3 eval pack version metadata and lock fields.",
        "mimeType": "application/json",
    },
    {
        "uriTemplate": "exemplumlab://recipes/{recipe_id}",
        "name": "Public recipe",
        "description": "Public v3 recipe, manifest reference, and YAML metadata.",
        "mimeType": "application/json",
    },
]

PROMPTS: dict[str, dict[str, Any]] = {
    "find_model_for_task": {
        "description": "Guide an agent through finding a small local model for a task.",
        "arguments": [
            {"name": "task", "description": "Task or workflow to automate.", "required": True}
        ],
        "template": (
            "Find a small local model for this task: {task}. Use list_tasks/get_task, "
            "list_models, get_model, search, list_suites, and get_leaderboard. Consider VRAM "
            "budgets, model size, runtime, quantization, license, and measured vs estimated "
            "VRAM. Check response state/source fields so platform-verified results are "
            "distinguished from self_reported community PR submissions. Return the best "
            "base-model profile and, if no model is a good fit, note that a task-specific "
            "tuning recipe may be needed."
        ),
    },
    "compare_models": {
        "description": "Compare candidate models on deterministic task results and serving profiles.",
        "arguments": [
            {"name": "task", "description": "Task to compare models on.", "required": True},
            {
                "name": "models",
                "description": "Optional comma-separated model slugs to compare.",
                "required": False,
            },
        ],
        "template": (
            "Compare models for the task: {task}. Candidate model slugs: {models}. Use "
            "list_models/get_model, get_model_runs, and get_leaderboard; include model size, "
            "VRAM profile, measured/estimated source, pack results, latency, verification "
            "state/source, and caveats. Do not compare task-scoped variants as if they were "
            "base models."
        ),
    },
    "build_tuning_recipe": {
        "description": "Guide an agent through building a validated task-specific tuning recipe.",
        "arguments": [{"name": "task", "description": "Task to tune for.", "required": True}],
        "template": (
            "Plan a tuning recipe for this task: {task}. Find the task, its Training Packs, "
            "public recipes, and a base model profile that fits the constraints; use "
            "get_training_pack/get_recipe_manifest and prepare content in a fork of "
            "https://github.com/ExemplumLab/packs via a pull request. Explain training pack "
            "hashes, method, evaluation packs, sealed gate commitments, and local validation. "
            "Never train on dev or sealed eval cases, and never include sealed outputs."
        ),
    },
}


class ToolError(RuntimeError):
    """Expected tool-level error shown to the MCP client."""


class McpServer:
    def __init__(
        self,
        client: ExemplumLabClient,
        *,
        content_root: Path,
        docs_root: Path | None = None,
    ) -> None:
        self.client = client
        self.content_root = Path(content_root).resolve()
        self.docs_root = (
            Path(docs_root).resolve() if docs_root is not None else self.content_root / "docs"
        )

    # JSON-RPC / MCP entry point -----------------------------------------
    def handle_message(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return _error(None, -32600, "invalid JSON-RPC message")
        method = message.get("method")
        request_id = message.get("id")
        if not isinstance(method, str):
            return _error(request_id, -32600, "missing JSON-RPC method")
        params = message.get("params")
        if params is not None and not isinstance(params, dict):
            return _error(request_id, -32602, "params must be an object")
        params = params or {}
        if method.startswith("notifications/"):
            return None
        try:
            if method == "initialize":
                return _result(request_id, self._initialize(params))
            if method == "ping":
                return _result(request_id, {})
            if method == "tools/list":
                return _result(request_id, {"tools": TOOL_DEFINITIONS})
            if method == "tools/call":
                return _result(request_id, self._call_tool(params))
            if method == "resources/list":
                return _result(request_id, {"resources": self._list_resources()})
            if method == "resources/templates/list":
                return _result(request_id, {"resourceTemplates": RESOURCE_TEMPLATES})
            if method == "resources/read":
                return _result(request_id, self._read_resource(params))
            if method == "prompts/list":
                return _result(
                    request_id,
                    {
                        "prompts": [
                            {
                                "name": name,
                                "description": prompt["description"],
                                "arguments": prompt["arguments"],
                            }
                            for name, prompt in PROMPTS.items()
                        ]
                    },
                )
            if method == "prompts/get":
                return _result(request_id, self._get_prompt(params))
            return _error(request_id, -32601, f"method not found: {method}")
        except (ToolError, ExemplumLabAPIError) as exc:
            if method == "tools/call":
                return _result(request_id, _tool_error(str(exc)))
            return _error(request_id, -32602, str(exc))
        except Exception as exc:  # noqa: BLE001 - MCP server must not crash on a request
            LOGGER.exception("unhandled MCP request error")
            return _error(request_id, -32603, f"internal error: {exc}")

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        protocol = (
            requested
            if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS
            else LATEST_PROTOCOL_VERSION
        )
        return {
            "protocolVersion": protocol,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
                "prompts": {"listChanged": False},
            },
            "serverInfo": {
                "name": "exemplumlab",
                "title": "ExemplumLab",
                "version": FRAMEWORK_VERSION,
            },
            "instructions": (
                "Use ExemplumLab public v3 analysis tools to browse tasks, models, packs, cases, "
                "training packs, recipes, suites, leaderboards, and search. Responses preserve "
                "verification state and source: verified/platform records are platform-verified, "
                "while self_reported/community_pr records are unverified community PR "
                "submissions. Reads are anonymous; contribute content through GitHub pull "
                "requests to https://github.com/ExemplumLab/packs. Use validate_contribution, "
                "scaffold_contribution, and get_contribution_guide for local validation and PR "
                "preparation. Never train on dev or sealed eval cases and never include sealed "
                "content or outputs."
            ),
        }

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ToolError("tools/call requires a tool name and object arguments")
        try:
            payload = self._dispatch_tool(name, arguments)
        except (ToolError, ExemplumLabAPIError) as exc:
            return _tool_error(str(exc))
        text = (
            payload
            if isinstance(payload, str)
            else json.dumps(payload, indent=2, sort_keys=True, default=str)
        )
        return {"content": [{"type": "text", "text": text}], "isError": False}

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> Any:
        definition = next((tool for tool in TOOL_DEFINITIONS if tool["name"] == name), None)
        if definition is None:
            raise ToolError(f"unknown tool {name!r}")
        _validate_arguments(definition["inputSchema"], args)
        if name in LOCAL_TOOL_NAMES:
            return self._dispatch_local_tool(name, args)
        method_name = TOOL_READ_METHODS.get(name)
        if method_name is None:
            raise ToolError(f"tool {name!r} is not implemented")
        method = getattr(self.client, method_name, None)
        if method is None:
            raise ToolError(f"tool {name!r} is not supported by this client")
        return method(**args)

    def _dispatch_local_tool(self, name: str, args: dict[str, Any]) -> Any:
        try:
            if name == "validate_contribution":
                return validate_contribution(
                    self.content_root,
                    kind=args["kind"],
                    path=args["path"],
                )
            if name == "scaffold_contribution":
                return scaffold_contribution(
                    self.content_root,
                    kind=args["kind"],
                    id=args["id"],
                    version=args.get("version"),
                )
            return get_contribution_guide()
        except ContributionError as exc:
            raise ToolError(str(exc)) from exc

    def _list_resources(self) -> list[dict[str, Any]]:
        return [
            {
                "uri": uri,
                "name": name,
                "description": description,
                "mimeType": "text/markdown",
            }
            for uri, (_, name, description) in DOC_RESOURCES.items()
        ]

    def _resource_path(self, relative: str) -> Path:
        if relative == "CONTRIBUTING.md":
            return self.content_root / relative
        return self.docs_root / relative

    def _read_resource(self, params: dict[str, Any]) -> dict[str, Any]:
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            raise ToolError("resources/read requires a uri")
        if uri in DOC_RESOURCES:
            relative, _, _ = DOC_RESOURCES[uri]
            path = self._resource_path(relative)
            if not path.is_file():
                raise ToolError(f"documentation resource not found: {relative}")
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "text/markdown",
                        "text": path.read_text(encoding="utf-8"),
                    }
                ]
            }
        parsed = urlparse(uri)
        if parsed.scheme != "exemplumlab":
            raise ToolError(f"unknown resource URI {uri!r}")
        raw_path = parsed.path.lstrip("/")
        if parsed.netloc == "tasks":
            task_id = _resource_segment(raw_path, uri)
            return _json_resource(uri, self._dispatch_tool("get_task", {"task_id": task_id}))
        if parsed.netloc == "models":
            slug = _resource_segment(raw_path, uri)
            return _json_resource(uri, self._dispatch_tool("get_model", {"slug": slug}))
        if parsed.netloc == "recipes":
            recipe_id = _resource_segment(raw_path, uri)
            return _json_resource(uri, self._dispatch_tool("get_recipe", {"recipe_id": recipe_id}))
        if parsed.netloc == "packs":
            parts = raw_path.split("/")
            if len(parts) != 2:
                raise ToolError(f"invalid pack resource URI {uri!r}")
            pack_id = _resource_segment(parts[0], uri)
            version = _resource_segment(parts[1], uri)
            return _json_resource(
                uri,
                self._dispatch_tool("get_pack", {"pack_id": pack_id, "version": version}),
            )
        raise ToolError(f"unknown resource URI {uri!r}")

    def _get_prompt(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or name not in PROMPTS:
            raise ToolError(f"unknown prompt {name!r}")
        prompt = PROMPTS[name]
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise ToolError("prompt arguments must be an object")
        values: dict[str, str] = {}
        for argument in prompt["arguments"]:
            key = str(argument["name"])
            value = arguments.get(key)
            if argument.get("required") and (not isinstance(value, str) or not value):
                raise ToolError(f"missing required prompt argument {key!r}")
            if isinstance(value, str):
                values[key] = value
            else:
                values[key] = "(not specified)"
        text = str(prompt["template"]).format_map(values)
        return {
            "description": prompt["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }


def _validate_arguments(schema: dict[str, Any], args: dict[str, Any]) -> None:
    properties = schema.get("properties", {})
    unknown = sorted(set(args) - set(properties))
    if unknown:
        raise ToolError(f"unexpected argument(s): {', '.join(unknown)}")
    for key in schema.get("required", []):
        if key not in args:
            raise ToolError(f"missing required argument {key!r}")
    for key, value in args.items():
        _validate_value(key, value, properties[key])


def _validate_value(key: str, value: Any, spec: dict[str, Any]) -> None:
    expected = spec.get("type")
    if expected == "string":
        if not isinstance(value, str):
            raise ToolError(f"argument {key!r} must be a string")
        minimum = spec.get("minLength")
        if minimum is not None and len(value) < minimum:
            raise ToolError(f"argument {key!r} must be at least {minimum} characters")
        maximum = spec.get("maxLength")
        if maximum is not None and len(value) > maximum:
            raise ToolError(f"argument {key!r} must be at most {maximum} characters")
    elif expected == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ToolError(f"argument {key!r} must be an integer")
        _validate_bounds(key, value, spec)
    elif expected == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolError(f"argument {key!r} must be a number")
        _validate_bounds(key, value, spec)
    elif expected == "boolean":
        if not isinstance(value, bool):
            raise ToolError(f"argument {key!r} must be a boolean")
    elif expected == "object" and not isinstance(value, dict):
        raise ToolError(f"argument {key!r} must be an object")
    enum = spec.get("enum")
    if enum is not None and value not in enum:
        allowed = ", ".join(str(item) for item in enum)
        raise ToolError(f"argument {key!r} must be one of: {allowed}")


def _validate_bounds(key: str, value: float, spec: dict[str, Any]) -> None:
    minimum = spec.get("minimum")
    if minimum is not None and value < minimum:
        raise ToolError(f"argument {key!r} must be >= {minimum}")
    maximum = spec.get("maximum")
    if maximum is not None and value > maximum:
        raise ToolError(f"argument {key!r} must be <= {maximum}")
    exclusive = spec.get("exclusiveMinimum")
    if exclusive is not None and value <= exclusive:
        raise ToolError(f"argument {key!r} must be > {exclusive}")


def _resource_segment(raw: str, uri: str) -> str:
    value = unquote(raw)
    if not value or "/" in value:
        raise ToolError(f"invalid resource URI {uri!r}")
    return value


def _result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _tool_error(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "isError": True}


def _json_resource(uri: str, payload: Any) -> dict[str, Any]:
    return {
        "contents": [
            {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(payload, indent=2, sort_keys=True, default=str),
            }
        ]
    }


def run_stdio(server: McpServer, stdin: Any = None, stdout: Any = None) -> int:
    source = stdin or sys.stdin
    target = stdout or sys.stdout
    for line in source:
        text = line.strip()
        if not text:
            continue
        try:
            message = json.loads(text)
        except json.JSONDecodeError:
            response: dict[str, Any] | None = _error(None, -32700, "parse error")
        else:
            response = server.handle_message(message)
        if response is not None:
            target.write(json.dumps(response, separators=(",", ":"), default=str) + "\n")
            target.flush()
    return 0


def origin_allowed(origin: str | None, allowed_origins: set[str]) -> bool:
    if not origin:
        return True
    if origin in allowed_origins:
        return True
    parsed = urlparse(origin)
    if parsed.scheme not in {"http", "https"}:
        return False
    return parsed.hostname in {"localhost", "127.0.0.1", "::1"}


def _make_handler(server: McpServer, allowed_origins: set[str]):
    class McpHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "exemplumlab-mcp"
        sys_version = ""

        def _origin_allowed(self) -> bool:
            return origin_allowed(self.headers.get("Origin"), allowed_origins)

        def _send_json(self, status: int, body: dict[str, Any] | None = None) -> None:
            payload = b"" if body is None else json.dumps(body, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            if payload:
                self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802
            self.close_connection = True
            self.send_response(405)
            self.send_header("Allow", "POST")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if not self._origin_allowed():
                self._send_json(403, {"error": "origin not allowed"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid content length"})
                return
            if length <= 0 or length > 2_000_000:
                self._send_json(413, {"error": "request body missing or too large"})
                return
            raw = self.rfile.read(length)
            try:
                message = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, _error(None, -32700, "parse error"))
                return
            response = server.handle_message(message)
            if response is None:
                self._send_json(202, None)
                return
            self._send_json(200, response)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            LOGGER.debug("mcp http: " + format, *args)

    return McpHTTPHandler


def create_http_server(
    server: McpServer,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    allowed_origins: set[str] | None = None,
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _make_handler(server, allowed_origins or set()))


def run_http(
    server: McpServer,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    allowed_origins: set[str] | None = None,
) -> int:
    httpd = create_http_server(
        server,
        host=host,
        port=port,
        allowed_origins=allowed_origins,
    )
    LOGGER.info("ExemplumLab MCP listening on http://%s:%s/mcp", host, port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ExemplumLab public contributor MCP server")
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("EXEMPLUMLAB_API_URL", "http://127.0.0.1:8000"),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--content-root", type=Path, default=Path("."))
    parser.add_argument("--docs-root", type=Path, default=None)
    parser.add_argument(
        "--allowed-origin",
        action="append",
        default=[],
        help="Extra allowed Origin values for HTTP mode",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
    )
    docs_root = args.docs_root
    if docs_root is None:
        configured_docs = os.environ.get("EXEMPLUMLAB_DOCS_ROOT")
        if configured_docs:
            docs_root = Path(configured_docs)
    client = ExemplumLabClient(args.api_url)
    server = McpServer(client, content_root=args.content_root, docs_root=docs_root)
    try:
        if args.transport == "http":
            return run_http(
                server,
                host=args.host,
                port=args.port,
                allowed_origins=set(args.allowed_origin),
            )
        return run_stdio(server)
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
