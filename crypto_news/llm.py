"""Loads the configured language model, and runs it for structured results."""

from typing import Any, TypeVar

from pydantic import BaseModel
from pydantic_ai import Agent, NativeOutput
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import Model, infer_model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModelSettings

Result = TypeVar("Result", bound=BaseModel)

# Ollama enforces the schema, but does not show it to the model.
_SCHEMA_PROMPT = "Answer in JSON. Follow the descriptions in this schema:\n{schema}"


def _is_error(response: ModelResponse) -> bool:
    """Some providers send their own error message as if it were the answer."""
    return (response.text or "").lstrip().upper().startswith(("[ERROR", "ERROR:"))


def load_model(names: str) -> Model:
    """Load a `provider:model`. In a list separated by commas, the later ones are backups."""
    first, *backups = [name.strip() for name in names.split(",") if name.strip()]
    if not backups:
        return infer_model(first)
    return FallbackModel(first, *backups, fallback_on=[ModelAPIError, _is_error])


async def run_structured(
    agent: Agent[None, Any], prompt: str, model: Model | str, output: type[Result]
) -> Result:
    if isinstance(model, str):
        model = load_model(model)
    if model.system == "ollama" and model.profile.get("supports_json_schema_output"):
        # A local Ollama server can enforce the output schema. Other models return a tool call.
        settings = OpenAIChatModelSettings(
            openai_reasoning_effort="none", max_tokens=1000, temperature=0
        )
        native = await agent.run(
            prompt,
            model=model,
            output_type=NativeOutput(output, template=_SCHEMA_PROMPT),
            model_settings=settings,
        )
        return native.output
    return (await agent.run(prompt, model=model, output_type=output)).output
