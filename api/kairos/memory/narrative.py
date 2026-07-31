"""Layer-3 derivation: the cited, versioned narrative synthesis.

Re-derived from scratch every run (never an edit of the previous version) and
consumed by expression only — the main model's system prompt and the Mirror.
It must never reach the readers (standing rule 9); that boundary is enforced
where memory is retrieved, not here.
"""

import logging
import uuid

from pydantic import BaseModel, ConfigDict

from kairos.memory.facts import FactWithContext
from kairos.memory.llm import DigestLLMClient, render_memory_prompt
from kairos.models import Narrative, Trait

logger = logging.getLogger(__name__)


class NarrativeDraft(BaseModel):
    """Structured output: the profile text plus what it draws on."""

    model_config = ConfigDict(extra="forbid")

    text: str
    cited_trait_indices: list[int]
    cited_fact_indices: list[int]


def _render_traits(traits: list[Trait]) -> str:
    """Render the numbered trait list for the narrative prompt.

    Args:
        traits: The freshly derived traits.

    Returns:
        One line per trait including its if-then exceptions.

    Raises:
        TypeError: If ``traits`` holds non-``Trait`` items.
    """
    lines = []
    for index, trait in enumerate(traits):
        rendered = trait.base_tendency
        if trait.exceptions:
            carve_outs = "; ".join(
                f"except {exc.context}: {exc.direction}" for exc in trait.exceptions
            )
            rendered = f"{rendered} ({carve_outs})"
        lines.append(f"[{index}] {rendered}")
    return "\n".join(lines) if lines else "(none)"


def _render_fact_lines(facts: list[FactWithContext]) -> str:
    """Render the numbered fact list for the narrative prompt.

    Args:
        facts: The freshly derived facts.

    Returns:
        One line per fact.

    Raises:
        TypeError: If ``facts`` holds non-``FactWithContext`` items.
    """
    return "\n".join(f"[{index}] {item.fact.text}" for index, item in enumerate(facts))


async def derive_narrative(
    user_id: uuid.UUID,
    facts: list[FactWithContext],
    traits: list[Trait],
    previous_version: int,
    client: DigestLLMClient,
) -> Narrative | None:
    """Derive the user's narrative synthesis from the current traits and facts.

    Args:
        user_id: The user the narrative describes.
        facts: The freshly derived facts.
        traits: The freshly derived traits.
        previous_version: Version of the latest stored narrative (0 if none).
        client: LLM client for the synthesis call.

    Returns:
        The next narrative version, or ``None`` when there are no facts to
        speak from.

    Raises:
        DigestCallError: If the synthesis call fails.
        DigestParseError: If the structured reply fails validation.
        DigestPromptNotFoundError: If the narrative prompt is missing.
    """
    if not facts:
        return None
    prompt = render_memory_prompt(
        "narrative", traits=_render_traits(traits), facts=_render_fact_lines(facts)
    )
    draft = await client.complete_structured(prompt, NarrativeDraft, "narrative")

    cited_trait_ids = [traits[i].id for i in draft.cited_trait_indices if 0 <= i < len(traits)]
    cited_fact_ids = [facts[i].fact.id for i in draft.cited_fact_indices if 0 <= i < len(facts)]
    if len(traits) in draft.cited_trait_indices or len(facts) in draft.cited_fact_indices:
        logger.warning(
            "narrative citations look 1-based (dropped index == list length); "
            "traits cited=%s/%s facts cited=%s/%s",
            len(cited_trait_ids),
            len(draft.cited_trait_indices),
            len(cited_fact_ids),
            len(draft.cited_fact_indices),
        )
    narrative = Narrative(
        user_id=user_id,
        text=draft.text,
        cited_trait_ids=cited_trait_ids,
        cited_fact_ids=cited_fact_ids,
        version=previous_version + 1,
    )
    logger.info(
        "derived narrative v%d citing %d traits, %d facts (user=%s)",
        narrative.version,
        len(cited_trait_ids),
        len(cited_fact_ids),
        user_id,
    )
    return narrative
