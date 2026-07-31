"""Eval for the trait-reflection prompt (N12 layer 2).

Scores whether the reflection proposes the labeled tendencies with enough
congruent evidence, and whether it reports contradictions when the labeled
fact list contains them (the failure mode that matters: averaging them away).

    cd api && uv run braintrust eval evals/eval_trait_reflection.py
"""

from braintrust import Eval

from evals.common import contains_all, load_dataset
from kairos.memory.llm import default_digest_client, render_memory_prompt
from kairos.memory.traits import TraitReflection


async def task(input: str) -> list[dict]:
    """Reflect over one labeled fact list.

    Args:
        input: The rendered numbered fact list.

    Returns:
        The proposed traits as plain dicts, for display in Braintrust.

    Raises:
        kairos.memory.errors.DigestCallError: If the LLM call fails.
        kairos.memory.errors.DigestParseError: If the reply fails validation.
    """
    prompt = render_memory_prompt("trait_reflection", facts=input, established_dimensions="(none)")
    result = await default_digest_client().complete_structured(
        prompt, TraitReflection, "eval_traits"
    )
    return [trait.model_dump() for trait in result.traits]


def _matches(trait: dict, expectation: dict) -> bool:
    """Check whether one proposal satisfies one labeled expectation.

    Args:
        trait: A proposed trait (dumped ``ProposedTrait``).
        expectation: Labeled tendency keywords, evidence floor, and whether a
            contradiction must be reported.

    Returns:
        True when the tendency matches, carries enough congruent evidence,
        and reports (or correctly omits) contradictions.

    Raises:
        KeyError: If the trait dict is missing a schema field.
    """
    named = trait["dimension"] + " " + trait["base_tendency"]
    if not contains_all(named, expectation["tendency_keywords"]):
        return False
    if len(trait["congruent_fact_indices"]) < expectation["min_congruent"]:
        return False
    return not (expectation["contradiction_expected"] and not trait["contradictions"])


def trait_fidelity(output: list[dict], expected: list[dict], **kwargs: object) -> float:
    """Score: share of labeled tendencies some proposal satisfies.

    Args:
        output: The task's proposed traits.
        expected: The labeled expectations for this fact list.
        **kwargs: Ignored Braintrust extras.

    Returns:
        Fidelity in [0, 1].

    Raises:
        ZeroDivisionError: If a dataset row has no expectations.
    """
    hits = sum(
        1 for expectation in expected if any(_matches(trait, expectation) for trait in output)
    )
    return hits / len(expected)


Eval(
    "kairos-memory",
    data=lambda: load_dataset("trait_reflection"),
    task=task,
    scores=[trait_fidelity],
    experiment_name="trait_reflection",
)
