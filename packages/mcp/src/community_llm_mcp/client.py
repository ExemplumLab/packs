"""Anonymous sync client for the public ExemplumLab v3 analysis API."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx

USER_AGENT = "exemplumlab-mcp/0.2.0"


class ExemplumLabAPIError(RuntimeError):
    """Raised when the ExemplumLab API returns an error or cannot be reached."""


def _segment(value: str) -> str:
    return quote(value, safe="")


class ExemplumLabClient:
    """Thin unauthenticated client for public v3 ExemplumLab API endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Accept": "application/json", "User-Agent": USER_AGENT},
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _request(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_params = {key: value for key, value in (params or {}).items() if value is not None}
        try:
            response = self._client.get(path, params=clean_params)
        except httpx.HTTPError as exc:
            raise ExemplumLabAPIError(
                f"could not reach ExemplumLab API at {self.base_url}"
            ) from exc
        if response.status_code >= 400:
            detail: Any
            try:
                body = response.json()
                detail = body.get("detail", body) if isinstance(body, dict) else body
            except ValueError:
                detail = response.text[:500]
            raise ExemplumLabAPIError(f"API GET {path} returned {response.status_code}: {detail}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise ExemplumLabAPIError(f"API GET {path} returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise ExemplumLabAPIError(f"API GET {path} returned an unexpected payload")
        return payload

    def get_v3(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET a public v3 API path (``/v1/...``); legacy ``/v1/index`` paths are rejected."""
        if not isinstance(path, str) or not path.startswith("/v1/"):
            raise ValueError("v3 API paths must start with /v1/")
        base_path = path.split("?", 1)[0]
        if base_path == "/v1/index" or base_path.startswith("/v1/index/"):
            raise ValueError("legacy /v1/index routes are not part of the public v3 API")
        return self._request(path, params=params)

    # Tasks ---------------------------------------------------------------
    def list_tasks(
        self,
        *,
        q: str | None = None,
        family: str | None = None,
        has_training_pack: bool | None = None,
        has_models: bool | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        return self.get_v3(
            "/v1/tasks",
            {
                "q": q,
                "family": family,
                "has_training_pack": has_training_pack,
                "has_models": has_models,
                "limit": limit,
                "cursor": cursor,
            },
        )

    def get_task(self, task_id: str) -> dict[str, Any]:
        return self.get_v3(f"/v1/tasks/{_segment(task_id)}")

    # Models --------------------------------------------------------------
    def list_models(
        self,
        *,
        q: str | None = None,
        kind: str | None = None,
        family: str | None = None,
        provider: str | None = None,
        license: str | None = None,
        runtime: str | None = None,
        quantization: str | None = None,
        max_vram_gb: float | None = None,
        size: str | None = None,
        include_variants: bool | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        return self.get_v3(
            "/v1/models",
            {
                "q": q,
                "kind": kind,
                "family": family,
                "provider": provider,
                "license": license,
                "runtime": runtime,
                "quantization": quantization,
                "max_vram_gb": max_vram_gb,
                "size": size,
                "include_variants": include_variants,
                "limit": limit,
                "cursor": cursor,
            },
        )

    def get_model(self, slug: str) -> dict[str, Any]:
        return self.get_v3(f"/v1/models/{_segment(slug)}")

    def get_model_runs(
        self,
        slug: str,
        *,
        pack_id: str | None = None,
        profile_id: str | None = None,
        status: str | None = None,
        split: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        return self.get_v3(
            f"/v1/models/{_segment(slug)}/runs",
            {
                "pack_id": pack_id,
                "profile_id": profile_id,
                "status": status,
                "split": split,
                "limit": limit,
                "cursor": cursor,
            },
        )

    # Eval packs ----------------------------------------------------------
    def list_packs(
        self,
        *,
        q: str | None = None,
        task_id: str | None = None,
        family: str | None = None,
        category: str | None = None,
        provenance_policy: str | None = None,
        all_versions: bool | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        return self.get_v3(
            "/v1/packs",
            {
                "q": q,
                "task_id": task_id,
                "family": family,
                "category": category,
                "provenance_policy": provenance_policy,
                "all_versions": all_versions,
                "limit": limit,
                "cursor": cursor,
            },
        )

    def get_pack(self, pack_id: str, version: str) -> dict[str, Any]:
        return self.get_v3(f"/v1/packs/{_segment(pack_id)}/{_segment(version)}")

    def get_pack_cases(
        self,
        pack_id: str,
        version: str,
        *,
        q: str | None = None,
        category: str | None = None,
        difficulty: str | None = None,
        provenance_kind: str | None = None,
        task_id: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        return self.get_v3(
            f"/v1/packs/{_segment(pack_id)}/{_segment(version)}/cases",
            {
                "q": q,
                "category": category,
                "difficulty": difficulty,
                "provenance_kind": provenance_kind,
                "task_id": task_id,
                "limit": limit,
                "cursor": cursor,
            },
        )

    def get_pack_case(self, pack_id: str, version: str, case_id: str) -> dict[str, Any]:
        return self.get_v3(
            f"/v1/packs/{_segment(pack_id)}/{_segment(version)}/cases/{_segment(case_id)}"
        )

    # Training packs and recipes -----------------------------------------
    def list_training_packs(
        self,
        *,
        q: str | None = None,
        task_id: str | None = None,
        tier: str | None = None,
        publisher: str | None = None,
        license: str | None = None,
        provenance: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        return self.get_v3(
            "/v1/training-packs",
            {
                "q": q,
                "task_id": task_id,
                "tier": tier,
                "publisher": publisher,
                "license": license,
                "provenance": provenance,
                "limit": limit,
                "cursor": cursor,
            },
        )

    def get_training_pack(
        self,
        pack_id: str,
        *,
        version: str | None = None,
    ) -> dict[str, Any]:
        return self.get_v3(
            f"/v1/training-packs/{_segment(pack_id)}",
            {"version": version},
        )

    def list_recipes(
        self,
        *,
        q: str | None = None,
        method: str | None = None,
        task_id: str | None = None,
        bundle_id: str | None = None,
        license: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        return self.get_v3(
            "/v1/recipes",
            {
                "q": q,
                "method": method,
                "task_id": task_id,
                "bundle_id": bundle_id,
                "license": license,
                "limit": limit,
                "cursor": cursor,
            },
        )

    def get_recipe(self, recipe_id: str) -> dict[str, Any]:
        return self.get_v3(f"/v1/recipes/{_segment(recipe_id)}")

    def get_recipe_manifest(self, recipe_id: str) -> dict[str, Any]:
        return self.get_v3(f"/v1/recipes/{_segment(recipe_id)}/manifest")

    # Suites, leaderboards, search, agent manifest -----------------------
    def list_suites(self) -> dict[str, Any]:
        return self.get_v3("/v1/suites")

    def get_leaderboard(
        self,
        suite_id: str,
        *,
        version: str | None = None,
        q: str | None = None,
        family: str | None = None,
        license: str | None = None,
        runtime: str | None = None,
        quantization: str | None = None,
        max_vram_gb: float | None = None,
        size: str | None = None,
        sort: str | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        return self.get_v3(
            f"/v1/leaderboards/{_segment(suite_id)}",
            {
                "version": version,
                "q": q,
                "family": family,
                "license": license,
                "runtime": runtime,
                "quantization": quantization,
                "max_vram_gb": max_vram_gb,
                "size": size,
                "sort": sort,
                "limit": limit,
                "cursor": cursor,
            },
        )

    def search(
        self,
        q: str,
        *,
        types: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        return self.get_v3(
            "/v1/search",
            {"q": q, "types": types, "limit": limit},
        )

    def get_agent_manifest(self) -> dict[str, Any]:
        return self.get_v3("/v1/agent")
