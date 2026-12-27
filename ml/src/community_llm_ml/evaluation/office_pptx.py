from __future__ import annotations

from io import BytesIO
from typing import Any

from pptx import Presentation

ARTIFACT_NAME = "deck.pptx"


class OfficeArtifactError(ValueError):
    """Raised when an office artifact cannot be built or opened."""


def normalize_text(value: str) -> str:
    return " ".join(value.split())


def _body_shape(slide: Any) -> Any | None:
    for shape in slide.shapes:
        if shape.is_placeholder and shape.placeholder_format.idx == 1:
            return shape
    title = slide.shapes.title
    for shape in slide.shapes:
        if shape.is_placeholder and shape is not title:
            return shape
    return None


def _set_body_lines(shape: Any, lines: list[str]) -> None:
    frame = shape.text_frame
    frame.clear()
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = line


def build_presentation(deck: dict[str, Any]) -> Any:
    slides = deck.get("slides")
    if not isinstance(slides, list):
        raise OfficeArtifactError("deck.slides must be a list")
    presentation = Presentation()
    layout = next(
        (layout for layout in presentation.slide_layouts if layout.name == "Title and Content"),
        presentation.slide_layouts[1],
    )
    for raw in slides:
        if not isinstance(raw, dict):
            raise OfficeArtifactError("each slide must be an object")
        title = raw.get("title", "")
        body = raw.get("body", [])
        notes = raw.get("notes", "")
        if not isinstance(title, str) or not isinstance(notes, str):
            raise OfficeArtifactError("slide title and notes must be strings")
        if not isinstance(body, list) or not all(isinstance(line, str) for line in body):
            raise OfficeArtifactError("slide body must be a list of strings")
        slide = presentation.slides.add_slide(layout)
        if slide.shapes.title is not None:
            slide.shapes.title.text = title
        body_shape = _body_shape(slide)
        if body_shape is None:
            raise OfficeArtifactError("slide layout is missing a body placeholder")
        _set_body_lines(body_shape, body)
        if notes:
            slide.notes_slide.notes_text_frame.text = notes
    return presentation


def describe_presentation(presentation: Any) -> list[dict[str, Any]]:
    slides: list[dict[str, Any]] = []
    for index, slide in enumerate(presentation.slides, start=1):
        title_shape = slide.shapes.title
        title = title_shape.text_frame.text if title_shape is not None else ""
        body_shape = _body_shape(slide)
        body = (
            [paragraph.text for paragraph in body_shape.text_frame.paragraphs]
            if body_shape is not None
            else []
        )
        notes = ""
        if slide.has_notes_slide:
            notes_frame = slide.notes_slide.notes_text_frame
            notes = notes_frame.text if notes_frame is not None else ""
        slides.append({"index": index, "title": title, "body": body, "notes": notes})
    return slides


def set_slide_text(
    presentation: Any, index: int, *, title: str | None, body: list[str] | None
) -> None:
    slide = presentation.slides[index - 1]
    if title is not None:
        if slide.shapes.title is None:
            raise OfficeArtifactError("slide has no title placeholder")
        slide.shapes.title.text = title
    if body is not None:
        body_shape = _body_shape(slide)
        if body_shape is None:
            raise OfficeArtifactError("slide has no body placeholder")
        _set_body_lines(body_shape, body)


def set_slide_notes(presentation: Any, index: int, notes: str) -> None:
    slide = presentation.slides[index - 1]
    slide.notes_slide.notes_text_frame.text = notes


def move_slide(presentation: Any, from_index: int, to_index: int) -> None:
    slide_ids = presentation.slides._sldIdLst
    elements = list(slide_ids)
    element = elements[from_index - 1]
    slide_ids.remove(element)
    slide_ids.insert(to_index - 1, element)


def export_presentation(presentation: Any) -> bytes:
    buffer = BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


def read_deck(data: bytes) -> list[dict[str, Any]]:
    if not data:
        raise OfficeArtifactError("empty artifact")
    try:
        presentation = Presentation(BytesIO(data))
        described = describe_presentation(presentation)
    except Exception as exc:
        raise OfficeArtifactError(f"cannot open presentation: {exc}") from exc
    return [
        {
            "title": normalize_text(slide["title"]),
            "body": [normalize_text(line) for line in slide["body"] if normalize_text(line)],
            "notes": normalize_text(slide["notes"]),
        }
        for slide in described
    ]
