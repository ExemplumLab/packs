from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from community_llm_ml.evaluation.harness import ModelResponse
from community_llm_ml.evaluation.packs import (
    PackError,
    ToolCallExpected,
    load_pack,
    load_version_lock,
    verify_version_lock,
)
from community_llm_ml.evaluation.run_pack import run_pack
from scripts.build_sealed_split import build_sealed_split

ROOT = Path(__file__).resolve().parents[2]
PUBLIC_PACK = ROOT / "tuning" / "evals" / "data-sourcing" / "2026-12"


def _copy_pack(tmp_path: Path) -> Path:
    destination = tmp_path / "pack"
    shutil.copytree(PUBLIC_PACK, destination)
    return destination


def _write_source(pack: Path, path: Path, count: int = 5) -> Path:
    dev = load_pack(pack).cases
    selected = []
    covered: set[str] = set()
    for case in dev:
        if case.category not in covered:
            selected.append(case)
            covered.add(case.category)
    for case in dev:
        if len(selected) >= count:
            break
        if case not in selected:
            selected.append(case)
    cases = []
    for index, case in enumerate(selected[:count], start=1):
        raw = case.model_dump(mode="json", by_alias=True, exclude_none=True)
        raw["id"] = f"sealed-{index:03d}"
        raw["prompt"] = f"Sealed check {index}. {case.prompt}"
        cases.append(raw)
    path.write_text("\n".join(json.dumps(case, sort_keys=True) for case in cases) + "\n")
    return path


class ExpectedSequenceClient:
    def __init__(self, pack) -> None:  # noqa: ANN001
        self.by_prompt = {case.prompt: case for case in pack.cases}
        self.cursor: dict[str, int] = {}

    def complete(self, messages, tools, *, max_tokens, temperature, seed):  # noqa: ANN001
        prompt = messages[1]["content"]
        case = self.by_prompt[prompt]
        expected = case.expected
        index = self.cursor.get(prompt, 0)
        if isinstance(expected, ToolCallExpected) and index < len(expected.calls):
            call = expected.calls[index]
            self.cursor[prompt] = index + 1
            return ModelResponse(
                tool_calls=[
                    {
                        "id": f"{case.id}-{index}",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments),
                        },
                    }
                ]
            )
        return ModelResponse(content="done")


def test_builder_writes_sealed_pack_and_public_commitment(tmp_path: Path) -> None:
    pack_path = _copy_pack(tmp_path)
    source = _write_source(pack_path, tmp_path / "sealed.jsonl")
    output = tmp_path / "sealed-out"

    result = build_sealed_split(pack_path, source, output)

    sealed = load_pack(output)
    public = load_pack(pack_path)
    lock = load_version_lock(pack_path)
    assert sealed.spec.split == "sealed"
    assert len(sealed.cases) == 5
    assert result["sealed_cases_sha256"] == sealed.cases_sha256
    assert lock.sealed_cases_sha256 == sealed.cases_sha256
    assert lock.sealed_count == 5
    assert verify_version_lock(public) == []


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    pack_path = _copy_pack(tmp_path)
    source = _write_source(pack_path, tmp_path / "sealed.jsonl")
    output = tmp_path / "sealed-out"

    result = build_sealed_split(pack_path, source, output, dry_run=True)

    assert result["dry_run"] is True
    assert not output.exists()
    assert load_version_lock(pack_path).sealed_cases_sha256 is None


def test_builder_rejects_dev_id_collision(tmp_path: Path) -> None:
    pack_path = _copy_pack(tmp_path)
    dev = load_pack(pack_path)
    source = _write_source(pack_path, tmp_path / "sealed.jsonl")
    raw = source.read_text().splitlines()
    first = json.loads(raw[0])
    first["id"] = dev.cases[0].id
    raw[0] = json.dumps(first, sort_keys=True)
    source.write_text("\n".join(raw) + "\n")

    with pytest.raises(PackError, match="also exists in the dev pack"):
        build_sealed_split(pack_path, source, tmp_path / "sealed-out")


def test_builder_rejects_wrong_count(tmp_path: Path) -> None:
    pack_path = _copy_pack(tmp_path)
    source = _write_source(pack_path, tmp_path / "sealed.jsonl", count=4)

    with pytest.raises(PackError, match="needs 5-10 cases"):
        build_sealed_split(pack_path, source, tmp_path / "sealed-out", dry_run=True)


def test_sealed_pack_runs_and_records_sealed_split(tmp_path: Path) -> None:
    pack_path = _copy_pack(tmp_path)
    source = _write_source(pack_path, tmp_path / "sealed.jsonl")
    output = tmp_path / "sealed-out"
    build_sealed_split(pack_path, source, output)

    sealed = load_pack(output)
    result = run_pack(
        sealed,
        ExpectedSequenceClient(sealed),
        model_slug="scripted-expected",
        quantization="none",
    )
    assert result["pack"]["split"] == "sealed"
    assert result["summary"]["passed"] == 5
    assert all(item["detail"] == "passed" for item in result["items"])
    assert all("expected" not in (item.get("detail") or "") for item in result["items"])


def test_builder_rejects_output_under_public_evals_with_relative_pack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack_path = tmp_path / "tuning" / "evals" / "demo-pack" / "2027-01"
    shutil.copytree(PUBLIC_PACK, pack_path)
    source = _write_source(pack_path, tmp_path / "sealed.jsonl")
    # Reuse the fixture pack as if it lived under tuning/evals for the guard check.
    spec = (pack_path / "pack.yaml").read_text()
    (pack_path / "pack.yaml").write_text(spec.replace("id: data-sourcing", "id: demo-pack"))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PackError, match="must not live under tuning/evals"):
        build_sealed_split(
            Path("tuning/evals/demo-pack/2027-01"),
            source,
            tmp_path / "tuning" / "evals" / "demo-pack" / "2027-01" / "sealed",
        )


def test_run_pack_refuses_mislabelled_split(tmp_path: Path) -> None:
    pack = load_pack(_copy_pack(tmp_path))
    with pytest.raises(ValueError, match="refusing to record"):
        run_pack(
            pack,
            ExpectedSequenceClient(pack),
            model_slug="scripted-expected",
            quantization="none",
            split="sealed",
        )
