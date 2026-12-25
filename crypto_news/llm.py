"""Loads the configured language model, and runs it for structured results."""

from typing import Any, TypeVar

from pydantic import BaseModel
from pydantic_ai import Agent, NativeOutput
from pydantic_ai.models import Model, infer_model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModelSettings

Result = TypeVar("Result", bound=BaseModel)


def load_model(names: str) -> Model:
    """Load a `provider:model`. In a list separated by commas, the later ones are backups."""
    first, *backups = [name.strip() for name in names.split(",") if name.strip()]
    return FallbackModel(first, *backups) if backups else infer_model(first)


async def run_structured(
    agent: Agent[None, Any], prompt: str, model: Model | str, output: type[Result]
) -> Result:
    if isinstance(model, str):
        model = load_model(model)
    if model.system == "ollama" and model.profile.get("supports_json_schema_output"):
        # A local Ollama server can enforce the output schema. Other models return a tool call.
        settings = OpenAIChatModelSettings(openai_reasoning_effort="none", max_tokens=1000)
        native = await agent.run(
            prompt, model=model, output_type=NativeOutput(output), model_settings=settings
        )
        return native.output
    return (await agent.run(prompt, model=model, output_type=output)).output
