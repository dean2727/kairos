"""Eval for the narrative-synthesis prompt (N12 layer 3).

Scores coverage of what the profile must mention, the length budget, and
citation validity (a narrative that draws on nothing is a hallucination
with good manners).

    cd api && uv run braintrust eval evals/eval_narrative.py
"""

from braintrust import Eval

from evals.common import load_dataset
from kairos.memory.llm import default_digest_client, load_memory_prompt
from kairos.memory.narrative import NarrativeDraft


async def task(input: dict) -> dict:
    """Synthesize one labeled trait/fact set into a narrative.

    Args:
        input: Rendered ``traits`` and ``facts`` blocks.

    Returns:
        The draft as a plain dict, for display in Braintrust.

    Raises:
        kairos.memory.errors.DigestCallError: If the LLM call fails.
        kairos.memory.errors.DigestParseError: If the reply fails validation.
    """
    prompt = load_memory_prompt("narrative").format(traits=input["traits"], facts=input["facts"])
    result = await default_digest_client().complete_structured(
        prompt, NarrativeDraft, "eval_narrative"
    )
    return result.model_dump()


def narrative_quality(output: dict, expected: dict, **kwargs: object) -> float:
    """Score: mention coverage, gated by length budget and non-empty citations.

    Args:
        output: The task's narrative draft.
        expected: Labeled must-mention terms and the word budget.
        **kwargs: Ignored Braintrust extras.

    Returns:
        Coverage in [0, 1]; 0 when over budget or citing nothing.

    Raises:
        KeyError: If the draft dict is missing a schema field.
    """
    text = output["text"]
    if len(text.split()) > expected["max_words"]:
        return 0.0
    if not output["cited_trait_indices"] and not output["cited_fact_indices"]:
        return 0.0
    mentioned = sum(1 for term in expected["must_mention"] if term.lower() in text.lower())
    return mentioned / len(expected["must_mention"])


Eval(
    "kairos-memory",
    data=lambda: load_dataset("narrative"),
    task=task,
    scores=[narrative_quality],
    experiment_name="narrative",
)
