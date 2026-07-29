"""Local (no-network) reader features: embeddings, scatter, counters, z-scores."""

import asyncio
import hashlib
import logging
from functools import lru_cache

import numpy as np

from kairos.decision.readers_types import BaselineStat, FeatureVector, reader_settings
from kairos.models import EMBEDDING_DIM, FeatureValue

logger = logging.getLogger(__name__)

# sentence-transformers is an optional heavyweight dependency; when absent we
# fall back to a deterministic stub so the pipeline still runs end to end.
try:
    from sentence_transformers import SentenceTransformer

    _HAVE_SENTENCE_TRANSFORMERS = True
except ImportError:
    SentenceTransformer = None  # type: ignore[assignment]
    _HAVE_SENTENCE_TRANSFORMERS = False

# Raw values without a usable baseline are uncalibrated; discount their trust.
_UNCALIBRATED_RELIABILITY = 0.5


@lru_cache
def _real_model() -> "SentenceTransformer":
    """Load and cache the configured sentence-transformers model.

    Returns:
        The loaded ``SentenceTransformer`` instance.

    Raises:
        OSError: If the model weights cannot be downloaded or read.
    """
    return SentenceTransformer(reader_settings().embedding_model)


def _stub_embedding(text: str) -> np.ndarray:
    """Produce a deterministic pseudo-embedding for one text.

    TODO: install sentence-transformers and remove this stub — it preserves
    only text identity (identical texts collide, distinct texts scatter),
    not semantic similarity.

    Args:
        text: Text to embed.

    Returns:
        A unit-norm vector of ``EMBEDDING_DIM`` floats, stable across runs.

    Raises:
        ValueError: If numpy rejects the derived seed (effectively never).
    """
    seed = int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")
    vector = np.random.default_rng(seed).standard_normal(EMBEDDING_DIM)
    return vector / np.linalg.norm(vector)


def _embed_sync(texts: list[str]) -> np.ndarray:
    """Embed texts synchronously (real model when available, else stub).

    Args:
        texts: Texts to embed.

    Returns:
        Array of shape ``(len(texts), EMBEDDING_DIM)``, rows unit-normalized.

    Raises:
        OSError: If the real model fails to load.
        ValueError: If a text cannot be encoded.
    """
    if _HAVE_SENTENCE_TRANSFORMERS:
        return np.asarray(_real_model().encode(texts, normalize_embeddings=True))
    return np.stack([_stub_embedding(text) for text in texts])


async def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts off the event loop.

    Args:
        texts: Texts to embed.

    Returns:
        Array of shape ``(len(texts), EMBEDDING_DIM)``.

    Raises:
        OSError: If the underlying model fails to load.
        ValueError: If a text cannot be encoded.
    """
    # encode() is CPU-bound and blocking; keep it off the event loop.
    return await asyncio.to_thread(_embed_sync, texts)


def interpretation_scatter(embeddings: np.ndarray) -> float:
    """Measure interpretation divergence as mean pairwise cosine distance.

    Args:
        embeddings: Unit-normalized embeddings, one row per interpretation.

    Returns:
        Mean pairwise cosine distance in ``[0, 2]``; ``0.0`` for fewer than
        two rows.

    Raises:
        ValueError: If ``embeddings`` is not a 2-D array.
    """
    n = embeddings.shape[0]
    if n < 2:
        return 0.0
    similarity = embeddings @ embeddings.T
    upper = similarity[np.triu_indices(n, k=1)]
    return float(np.mean(1.0 - upper))


def z_score(value: float, baseline: BaselineStat | None) -> tuple[float, float]:
    """Standardize a value against one user's own baseline.

    Args:
        value: Raw measurement.
        baseline: The user's running mean/std for this signal, if known.

    Returns:
        ``(z, reliability)`` when a usable baseline exists, else the raw
        value with a discounted reliability.

    Raises:
        TypeError: If ``value`` is not numeric.
    """
    if baseline is None or baseline.std <= 0.0:
        return value, _UNCALIBRATED_RELIABILITY
    return (value - baseline.mean) / baseline.std, 1.0


def z_feature(value: float, baseline: BaselineStat | None) -> FeatureValue:
    """Build a ``FeatureValue`` from a raw measurement and its baseline.

    Args:
        value: Raw measurement.
        baseline: The user's running mean/std for this signal, if known.

    Returns:
        The standardized (or raw-but-discounted) feature value.

    Raises:
        TypeError: If ``value`` is not numeric.
    """
    z, reliability = z_score(value, baseline)
    return FeatureValue(value=z, reliability=reliability)


def local_features(
    turn_count: int, rephrase_rate: float, baselines: dict[str, BaselineStat]
) -> FeatureVector:
    """Compute the cheap, non-network features for one turn.

    Args:
        turn_count: Turns elapsed in this session.
        rephrase_rate: Fraction of recent turns that were rephrases.
        baselines: This user's running baselines, keyed by feature name.

    Returns:
        Raw ``turn_count``/``rephrase_rate`` features plus idiographic
        ``*_z`` features for whichever baselines exist.

    Raises:
        TypeError: If inputs are not numeric.
    """
    features: FeatureVector = {
        "turn_count": FeatureValue(value=float(turn_count)),
        "rephrase_rate": FeatureValue(value=rephrase_rate),
    }
    raw = {"turn_count": float(turn_count), "rephrase_rate": rephrase_rate}
    # z-features appear only when a baseline exists — absent, not fabricated.
    features.update(
        {
            f"{name}_z": z_feature(value, baselines[name])
            for name, value in raw.items()
            if name in baselines
        }
    )
    return features
