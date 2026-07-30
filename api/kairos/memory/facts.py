"""Layer-1 derivation: digest facts from the verbatim tape, from scratch.

Facts are extracted per tape chunk with a structured LLM call, then merged
deterministically by embedding similarity — the same claim attested twice
accumulates attestations instead of duplicating. Per-channel precision comes
from attestation counts and channels never merge (standing rule 6); the
user-confirmed channel is only ever written by the Mirror (N13), never here.
"""

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from kairos.decision.readers_local import embed_texts
from kairos.memory.llm import DigestLLMClient, load_memory_prompt
from kairos.memory.settings import MemorySettings, memory_settings
from kairos.memory.tape import TapeChunk, render_tape_chunks
from kairos.models import ChannelPrecision, CommitmentStatus, DigestFact, Signal, Trace

logger = logging.getLogger(__name__)

# Order of precedence when merged attestations disagree on a commitment:
# a resolution (kept/broken) beats an open question; broken beats kept only
# by recency, handled by merge order (later attestations win ties).
_STATUS_MAP: dict[str, CommitmentStatus | None] = {
    "kept": CommitmentStatus.KEPT,
    "broken": CommitmentStatus.BROKEN,
    "open": CommitmentStatus.OPEN,
    "none": None,
}


class ExtractedFact(BaseModel):
    """Structured output: one atomic claim extracted from a tape chunk."""

    # extra="forbid" emits additionalProperties: false, required by strict mode.
    model_config = ConfigDict(extra="forbid")

    text: str
    context: str
    channel: Literal["stated", "behavioral"]
    verifiable_by_tape: bool
    # "none" instead of null keeps the JSON Schema strict-mode friendly.
    commitment_status: Literal["kept", "broken", "open", "none"]
    supporting_turns: list[int]


class FactExtraction(BaseModel):
    """Structured output: every fact one tape chunk supports."""

    model_config = ConfigDict(extra="forbid")

    facts: list[ExtractedFact]


class FactWithContext(BaseModel):
    """A derived fact plus the context text the schema stores only as a vector.

    The trait reflection pass needs context *text* (for exception labels and
    evidence scope); it exists only during the nightly run.
    """

    fact: DigestFact
    context: str


class _Draft:
    """One merged fact being accumulated across attestations (mutable)."""

    def __init__(
        self, extracted: ExtractedFact, trace_ids: list[uuid.UUID], attested_at: datetime
    ) -> None:
        """Found a draft from its first attestation.

        Args:
            extracted: The first extraction of this claim.
            trace_ids: Traces the attestation rests on.
            attested_at: When the newest supporting trace was recorded.

        Raises:
            TypeError: If inputs are not the declared types.
        """
        self.text = extracted.text
        self.context = extracted.context
        self.verifiable_by_tape = extracted.verifiable_by_tape
        self.commitment_status = _STATUS_MAP[extracted.commitment_status]
        self.channel_traces: dict[str, set[uuid.UUID]] = {"stated": set(), "behavioral": set()}
        self.channel_traces[extracted.channel].update(trace_ids)
        self.trace_ids: list[uuid.UUID] = list(trace_ids)
        self.last_attested_at = attested_at

    def absorb(
        self, extracted: ExtractedFact, trace_ids: list[uuid.UUID], attested_at: datetime
    ) -> None:
        """Fold a later attestation of the same claim into this draft.

        Args:
            extracted: The re-extraction of the claim.
            trace_ids: Traces the new attestation rests on.
            attested_at: When its newest supporting trace was recorded.

        Raises:
            KeyError: If ``extracted.channel`` is not a known channel.
        """
        self.channel_traces[extracted.channel].update(trace_ids)
        self.trace_ids.extend(tid for tid in trace_ids if tid not in self.trace_ids)
        self.verifiable_by_tape = self.verifiable_by_tape or extracted.verifiable_by_tape
        # Later attestations win: the tape is read oldest-first, so the most
        # recent word on a commitment's status is the current one.
        status = _STATUS_MAP[extracted.commitment_status]
        if status is not None:
            self.commitment_status = status
        self.last_attested_at = max(self.last_attested_at, attested_at)


def _attestation_precision(count: int) -> float:
    """Map an attestation count to a precision in [0, 1).

    ``n / (n + 1)``: a single attestation is worth 0.5, and confidence grows
    only with further evidence — never with elapsed time (standing rule 2).

    Args:
        count: Distinct supporting traces in one channel.

    Returns:
        The channel precision.

    Raises:
        TypeError: If ``count`` is not an int.
    """
    return count / (count + 1)


async def _extract_chunk(
    client: DigestLLMClient,
    chunk: TapeChunk,
    index: int,
    semaphore: asyncio.Semaphore,
) -> FactExtraction:
    """Run fact extraction on one tape chunk.

    Args:
        client: LLM client to call through.
        chunk: The rendered tape chunk.
        index: Chunk position, for the call name.
        semaphore: Concurrency bound shared across chunks.

    Returns:
        The chunk's extraction.

    Raises:
        DigestCallError: If the LLM call fails.
        DigestParseError: If the structured reply fails validation.
        DigestPromptNotFoundError: If the extraction prompt is missing.
    """
    prompt = load_memory_prompt("fact_extraction").format(tape=chunk.text)
    async with semaphore:
        return await client.complete_structured(prompt, FactExtraction, f"facts_{index}")


def _chunk_evidence(extracted: ExtractedFact, chunk: TapeChunk) -> tuple[list[uuid.UUID], datetime]:
    """Resolve an extraction's supporting turns to trace ids and a timestamp.

    Args:
        extracted: The extracted fact.
        chunk: The chunk it came from.

    Returns:
        ``(trace_ids, newest_supporting_time)``. Out-of-range turn numbers
        are dropped; an extraction with none left falls back to the whole
        chunk's newest time with no supporting traces.

    Raises:
        TypeError: If inputs are not the declared types.
    """
    valid = [turn for turn in extracted.supporting_turns if 0 <= turn < len(chunk.trace_ids)]
    if len(valid) < len(extracted.supporting_turns):
        logger.warning(
            "fact %r cited out-of-range turns %s",
            extracted.text,
            [t for t in extracted.supporting_turns if t not in valid],
        )
    trace_ids = [chunk.trace_ids[turn] for turn in valid]
    attested_at = max(
        (chunk.trace_times[turn] for turn in valid),
        default=max(chunk.trace_times),
    )
    return trace_ids, attested_at


async def derive_facts(
    user_id: uuid.UUID,
    traces: list[Trace],
    signals: list[Signal],
    client: DigestLLMClient,
    settings: MemorySettings | None = None,
) -> list[FactWithContext]:
    """Derive the user's full fact set from the verbatim tape, from scratch.

    Args:
        user_id: The user the facts belong to.
        traces: The user's traces, oldest first.
        signals: All the user's signals.
        client: LLM client for the extraction calls.
        settings: Memory settings; loaded from env when omitted.

    Returns:
        Merged facts with their context texts, in first-attestation order.

    Raises:
        DigestCallError: If an extraction call fails.
        DigestParseError: If a structured reply fails validation.
        DigestPromptNotFoundError: If the extraction prompt is missing.
        OSError: If the embedding model cannot load.
    """
    cfg = settings or memory_settings()
    if not traces:
        return []

    chunks = render_tape_chunks(traces, signals, cfg.chunk_turns)
    semaphore = asyncio.Semaphore(cfg.max_concurrency)
    extractions = await asyncio.gather(
        *(_extract_chunk(client, chunk, index, semaphore) for index, chunk in enumerate(chunks))
    )

    attestations = [
        (extracted, *_chunk_evidence(extracted, chunk))
        for chunk, extraction in zip(chunks, extractions, strict=True)
        for extracted in extraction.facts
    ]
    if not attestations:
        return []

    embeddings = await embed_texts([extracted.text for extracted, _, _ in attestations])

    # Deterministic merge: each attestation joins the first earlier draft
    # whose text embedding matches at/above the merge threshold.
    drafts: list[_Draft] = []
    draft_rows: list[np.ndarray] = []
    for (extracted, trace_ids, attested_at), row in zip(attestations, embeddings, strict=True):
        merged = False
        for draft, leader in zip(drafts, draft_rows, strict=True):
            if float(row @ leader) >= cfg.fact_merge_threshold:
                draft.absorb(extracted, trace_ids, attested_at)
                merged = True
                break
        if not merged:
            drafts.append(_Draft(extracted, trace_ids, attested_at))
            draft_rows.append(row)

    context_embeddings = await embed_texts([draft.context for draft in drafts])
    facts = [
        FactWithContext(
            fact=DigestFact(
                user_id=user_id,
                text=draft.text,
                embedding=[float(x) for x in row],
                context_embedding=[float(x) for x in context_row],
                verifiable_by_tape=draft.verifiable_by_tape,
                precision=ChannelPrecision(
                    behavioral=_attestation_precision(len(draft.channel_traces["behavioral"])),
                    stated=_attestation_precision(len(draft.channel_traces["stated"])),
                    user_confirmed=0.0,
                ),
                commitment_status=draft.commitment_status,
                supporting_trace_ids=draft.trace_ids,
                last_attested_at=draft.last_attested_at,
            ),
            context=draft.context,
        )
        for draft, row, context_row in zip(drafts, draft_rows, context_embeddings, strict=True)
    ]
    logger.info(
        "derived %d facts from %d attestations across %d chunks (user=%s)",
        len(facts),
        len(attestations),
        len(chunks),
        user_id,
    )
    return facts
