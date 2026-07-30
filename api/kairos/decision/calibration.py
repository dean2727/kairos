"""Per-signal, per-model calibration staircases (N5).

The decision layer only ever consumes calibrated ``FeatureValue``s. Curves are
hot-swappable through the registry: night refits replace a calibrator for a
(signal, model) pair and downstream scores change without callers changing.
Each calibrator carries a persistable version string for traces.
"""

import hashlib
import logging
import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol, runtime_checkable

import numpy as np
from sklearn.isotonic import IsotonicRegression

from kairos.models import FeatureValue

logger = logging.getLogger(__name__)


class CalibrationError(Exception):
    """Base class for all calibration-layer errors."""


class CalibratorConfigError(CalibrationError):
    """Raised when a calibrator is constructed with invalid parameters."""


class CalibrationApplyError(CalibrationError):
    """Raised when applying a fitted curve to a raw value fails."""


@runtime_checkable
class Calibrator(Protocol):
    """A fitted calibration curve for one (signal, model) staircase step."""

    def calibrate(self, signal: str, raw: FeatureValue) -> FeatureValue:
        """Map a raw feature reading to its calibrated counterpart.

        Args:
            signal: Name of the signal being calibrated.
            raw: The raw (value, reliability) pair from a reader.

        Returns:
            The calibrated ``FeatureValue``.

        Raises:
            CalibrationApplyError: If the curve cannot be applied.
        """
        ...

    def version(self) -> str:
        """Return a persistable identifier for this curve.

        Returns:
            A stable version string, recorded into traces so night refits
            remain attributable.

        Raises:
            CalibrationError: Never in practice; part of the protocol contract.
        """
        ...


def _params_version(prefix: str, *params: float) -> str:
    """Derive a deterministic version string from curve parameters.

    Args:
        prefix: Curve-family prefix (e.g. ``"platt"``).
        *params: Numeric parameters that define the curve.

    Returns:
        ``"{prefix}-{12-hex-char digest}"`` — stable for identical params.

    Raises:
        TypeError: If a parameter is not convertible to a float repr.
    """
    digest = hashlib.sha256(",".join(repr(float(p)) for p in params).encode()).hexdigest()
    return f"{prefix}-{digest[:12]}"


class IdentityCalibrator:
    """Day-one pass-through: value and reliability returned unchanged."""

    _VERSION = "identity-v1"

    def calibrate(self, signal: str, raw: FeatureValue) -> FeatureValue:
        """Return the raw reading unchanged.

        Args:
            signal: Name of the signal (unused; kept for the protocol).
            raw: The raw (value, reliability) pair.

        Returns:
            ``raw``, untouched.

        Raises:
            CalibrationApplyError: Never; identity cannot fail.
        """
        return raw

    def version(self) -> str:
        """Return the fixed identity version string.

        Returns:
            The constant ``"identity-v1"``.

        Raises:
            CalibrationError: Never.
        """
        return self._VERSION


class PlattCalibrator:
    """Small-data logistic curve: sigmoid(a * value + b).

    Parameters are fit offline (N16 fallback path) and passed to the
    constructor; this class only applies them.
    """

    def __init__(self, a: float, b: float, version: str | None = None) -> None:
        """Store the logistic parameters.

        Args:
            a: Slope of the logistic curve.
            b: Intercept of the logistic curve.
            version: Optional explicit version string; defaults to a
                deterministic digest of ``(a, b)``.

        Raises:
            CalibratorConfigError: If ``a`` or ``b`` is not finite
                (wraps ``TypeError``/``ValueError`` from float coercion).
        """
        try:
            self._a = float(a)
            self._b = float(b)
            if not (math.isfinite(self._a) and math.isfinite(self._b)):
                raise ValueError(f"non-finite Platt params: a={a!r}, b={b!r}")
        except (TypeError, ValueError) as exc:
            logger.exception("invalid Platt parameters")
            raise CalibratorConfigError(f"invalid Platt parameters: {exc}") from exc
        self._version = version or _params_version("platt", self._a, self._b)

    def calibrate(self, signal: str, raw: FeatureValue) -> FeatureValue:
        """Apply the logistic curve to the raw value; reliability passes through.

        Args:
            signal: Name of the signal being calibrated.
            raw: The raw (value, reliability) pair.

        Returns:
            Calibrated ``FeatureValue`` with value in (0, 1).

        Raises:
            CalibrationApplyError: If the raw value is non-finite
                (wraps ``OverflowError``/``ValueError`` from ``math.exp``).
        """
        try:
            z = self._a * raw.value + self._b
            if not math.isfinite(z):
                raise ValueError(f"non-finite logit for signal {signal!r}: {z!r}")
            # Numerically stable sigmoid: avoid exp overflow on large |z|.
            calibrated = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        except (OverflowError, ValueError) as exc:
            logger.exception("Platt calibration failed for signal %r", signal)
            raise CalibrationApplyError(f"Platt calibration failed for {signal!r}: {exc}") from exc
        return FeatureValue(value=calibrated, reliability=raw.reliability)

    def version(self) -> str:
        """Return the version string for this parameter set.

        Returns:
            The explicit or parameter-derived version string.

        Raises:
            CalibrationError: Never.
        """
        return self._version


class IsotonicCalibrator:
    """Data-rich staircase wrapping ``sklearn.isotonic.IsotonicRegression``.

    Accepts either a pre-fitted model or (x, y) pairs to fit at construction;
    the actual fitting from labeled outcomes happens in the night shift (N16).
    """

    def __init__(
        self,
        x: Sequence[float] | None = None,
        y: Sequence[float] | None = None,
        model: IsotonicRegression | None = None,
        version: str | None = None,
    ) -> None:
        """Wrap a fitted isotonic curve.

        Args:
            x: Raw-value knots to fit on (required unless ``model`` is given).
            y: Calibrated targets matching ``x``.
            model: A pre-fitted ``IsotonicRegression`` instance, used as-is.
            version: Optional explicit version string; defaults to a digest of
                the fitted knots.

        Raises:
            CalibratorConfigError: If neither ``model`` nor both ``x`` and
                ``y`` are provided, or if fitting fails (wraps sklearn's
                ``ValueError`` on mismatched/degenerate inputs).
        """
        try:
            if model is not None:
                self._model = model
            elif x is not None and y is not None:
                # Clip keeps out-of-range raw values on the curve's endpoints
                # instead of returning NaN.
                self._model = IsotonicRegression(out_of_bounds="clip")
                self._model.fit(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
            else:
                raise ValueError("provide either a fitted model or both x and y")
            knots_x = np.asarray(self._model.X_thresholds_, dtype=float)
            knots_y = np.asarray(self._model.y_thresholds_, dtype=float)
        except (ValueError, TypeError, AttributeError) as exc:
            logger.exception("isotonic calibrator construction failed")
            raise CalibratorConfigError(f"isotonic construction failed: {exc}") from exc
        self._version = version or _params_version("isotonic", *knots_x, *knots_y)

    def calibrate(self, signal: str, raw: FeatureValue) -> FeatureValue:
        """Look the raw value up on the staircase; reliability passes through.

        Args:
            signal: Name of the signal being calibrated.
            raw: The raw (value, reliability) pair.

        Returns:
            Calibrated ``FeatureValue``.

        Raises:
            CalibrationApplyError: If prediction fails or returns a non-finite
                value (wraps sklearn's ``ValueError``).
        """
        try:
            calibrated = float(self._model.predict(np.asarray([raw.value], dtype=float))[0])
            if not math.isfinite(calibrated):
                raise ValueError(f"non-finite isotonic output for signal {signal!r}")
        except (ValueError, TypeError) as exc:
            logger.exception("isotonic calibration failed for signal %r", signal)
            raise CalibrationApplyError(
                f"isotonic calibration failed for {signal!r}: {exc}"
            ) from exc
        return FeatureValue(value=calibrated, reliability=raw.reliability)

    def version(self) -> str:
        """Return the version string for this fitted curve.

        Returns:
            The explicit or knot-derived version string.

        Raises:
            CalibrationError: Never.
        """
        return self._version


class CalibrationRegistry:
    """Hot-swappable map of (signal, model_slug) -> fitted calibrator.

    Unknown pairs fall back to a shared ``IdentityCalibrator``, so day-one
    behavior is pass-through and night refits upgrade signals one at a time.
    """

    def __init__(self, default: Calibrator | None = None) -> None:
        """Create an empty registry.

        Args:
            default: Calibrator returned for unregistered (signal, model)
                pairs; defaults to ``IdentityCalibrator``.

        Raises:
            CalibratorConfigError: Never with the default; documented for
                subclasses that validate their default.
        """
        self._default: Calibrator = default if default is not None else IdentityCalibrator()
        self._curves: dict[tuple[str, str], Calibrator] = {}

    def get(self, signal: str, model_slug: str) -> Calibrator:
        """Return the calibrator for a (signal, model) pair.

        Args:
            signal: Name of the signal.
            model_slug: Model the raw value came from.

        Returns:
            The registered calibrator, or the default for unknown pairs.

        Raises:
            CalibrationError: Never; unknown pairs fall back to the default.
        """
        return self._curves.get((signal, model_slug), self._default)

    def set(self, signal: str, model_slug: str, calibrator: Calibrator) -> None:
        """Register (or hot-swap) the calibrator for a (signal, model) pair.

        Args:
            signal: Name of the signal.
            model_slug: Model the raw value comes from.
            calibrator: The fitted curve to use from now on.

        Returns:
            None.

        Raises:
            CalibratorConfigError: If ``calibrator`` does not satisfy the
                ``Calibrator`` protocol.
        """
        if not isinstance(calibrator, Calibrator):
            raise CalibratorConfigError(
                f"object for ({signal!r}, {model_slug!r}) does not implement Calibrator"
            )
        self._curves[(signal, model_slug)] = calibrator

    def calibrate_all(
        self, features: dict[str, FeatureValue], model_slug: str
    ) -> dict[str, FeatureValue]:
        """Calibrate a full feature vector for one model.

        Args:
            features: Raw features keyed by signal name.
            model_slug: Model the raw values came from.

        Returns:
            Calibrated features under the same keys — the only form the
            decision layer consumes.

        Raises:
            CalibrationApplyError: If any signal's curve fails to apply.
        """
        return {
            signal: self.get(signal, model_slug).calibrate(signal, raw)
            for signal, raw in features.items()
        }

    def versions(self, model_slug: str, signals: Sequence[str]) -> dict[str, str]:
        """Report the curve version used per signal, for trace rows.

        Args:
            model_slug: Model the signals come from.
            signals: Signal names to report on.

        Returns:
            Mapping of signal name to calibrator version string.

        Raises:
            CalibrationError: Never; unknown pairs report the default version.
        """
        return {signal: self.get(signal, model_slug).version() for signal in signals}


@lru_cache
def default_registry() -> CalibrationRegistry:
    """Return the process-wide calibration registry.

    One instance per process so a night refit can hot-swap a curve and every
    subsequent decision picks it up without re-wiring callers.

    Returns:
        The shared :class:`CalibrationRegistry` (identity pass-through until
        curves are registered).

    Raises:
        CalibratorConfigError: Never; the default registry needs no parameters.
    """
    return CalibrationRegistry()
