"""Eval for the fact-extraction prompt (N12 layer 1).

Runs the real prompt through the real digest client against human-labeled
tapes; scores recall of the expected claims with deterministic matchers.

    cd api && uv run braintrust eval evals/eval_fact_extraction.py
"""

from braintrust import Eval

from evals.common import contains_all, load_dataset
from kairos.memory.facts import FactExtraction
from kairos.memory.llm import default_digest_client, load_memory_prompt


async def task(input: str) -> list[dict]:
    """Extract facts from one labeled tape.

    Args:
        input: The rendered tape text.

    Returns:
        The extracted facts as plain dicts, for display in Braintrust.

    Raises:
        kairos.memory.errors.DigestCallError: If the LLM call fails.
        kairos.memory.errors.DigestParseError: If the reply fails validation.
    """
    prompt = load_memory_prompt("fact_extraction").format(tape=input)
    result = await default_digest_client().complete_structured(prompt, FactExtraction, "eval_facts")
    return [fact.model_dump() for fact in result.facts]


def _matches(fact: dict, expectation: dict) -> bool:
    """Check whether one extracted fact satisfies one labeled expectation.

    Args:
        fact: An extracted fact (dumped ``ExtractedFact``).
        expectation: Labeled keywords plus optional channel/status/flag pins.

    Returns:
        True when the fact carries the keywords and every pinned field.

    Raises:
        KeyError: If the fact dict is missing a schema field.
    """
    if not contains_all(fact["text"], expectation["keywords"]):
        return False
    if "channel" in expectation and fact["channel"] != expectation["channel"]:
        return False
    expected_status = expectation.get("commitment_status") or "none"
    if "commitment_status" in expectation and fact["commitment_status"] != expected_status:
        return False
    return not (
        "verifiable_by_tape" in expectation
        and fact["verifiable_by_tape"] != expectation["verifiable_by_tape"]
    )


def fact_recall(output: list[dict], expected: list[dict], **kwargs: object) -> float:
    """Score: share of labeled claims some extracted fact satisfies.

    Args:
        output: The task's extracted facts.
        expected: The labeled expectations for this tape.
        **kwargs: Ignored Braintrust extras.

    Returns:
        Recall in [0, 1].

    Raises:
        ZeroDivisionError: If a dataset row has no expectations (a labeling
            error worth failing loudly on).
    """
    hits = sum(1 for expectation in expected if any(_matches(fact, expectation) for fact in output))
    return hits / len(expected)


Eval(
    "kairos-memory",
    data=lambda: load_dataset("fact_extraction"),
    task=task,
    scores=[fact_recall],
    experiment_name="fact_extraction",
)
