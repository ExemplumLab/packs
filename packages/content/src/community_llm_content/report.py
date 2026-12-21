"""Validation report model shared by content validators."""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, Field, computed_field


class ValidationReport(BaseModel):
    """Aggregated validation outcome for a content repository."""

    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @computed_field
    @property
    def ok(self) -> bool:
        return not self.errors

    def add_error(self, message: str) -> None:
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def extend(
        self,
        errors: Iterable[str] = (),
        warnings: Iterable[str] = (),
    ) -> None:
        self.errors.extend(errors)
        self.warnings.extend(warnings)
