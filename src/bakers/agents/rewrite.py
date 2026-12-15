"""Follow-up rewrite (SPEC §9): the last question + the new one → one question that stands
alone ("and the brownie?" → "How much time do I need to make the brownie?").

One short LLM call with no tools, made only when the client carried a previous question.
It sees the user's own two questions and nothing else: no answers, no tool results, so the
secret recipe can't reach it. Anything odd it returns (empty, several lines, too long)
falls back to the question as asked.
"""

from dataclasses import dataclass
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage

# Longer than any real question; also the cap on a carried one (`Context`).
MAX_QUESTION = 500


@dataclass(frozen=True)
class Rewrite:
    question: str  # the standalone question, or the one asked if the rewrite was unusable
    usage: RunUsage


class Rewriter:
    def __init__(self, model: Model, prompt: Path, max_tokens: int) -> None:
        self._agent = Agent(
            model,
            name="rewrite",
            instructions=prompt.read_text(),
            model_settings=ModelSettings(temperature=0, max_tokens=max_tokens),
        )

    async def __call__(self, previous: str, question: str) -> Rewrite:
        result = await self._agent.run(f"Previous: {previous}\nLast: {question}\nRewrite:")
        return Rewrite(clean(result.output, question), result.usage)


def clean(output: str, question: str) -> str:
    """The model's rewrite, or `question` if it isn't one plain line of question size."""
    lines = [s for line in output.splitlines() if (s := line.strip())]
    if len(lines) != 1:
        return question
    text = lines[0].removeprefix("Rewrite:").strip().strip('"').strip()
    return text if 0 < len(text) <= MAX_QUESTION else question
