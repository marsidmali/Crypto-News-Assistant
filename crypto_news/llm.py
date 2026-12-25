"""Loads the configured language model."""

from pydantic_ai.models import Model, infer_model
from pydantic_ai.models.fallback import FallbackModel


def load_model(names: str) -> Model:
    """Load a `provider:model`. In a list separated by commas, the later ones are backups."""
    first, *backups = [name.strip() for name in names.split(",") if name.strip()]
    return FallbackModel(first, *backups) if backups else infer_model(first)
