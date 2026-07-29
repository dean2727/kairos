"""N5 acceptance check: swapping calibration curves changes downstream values.

Run:

    cd api && uv run python scripts/verify_calibration.py

Demonstrates that hot-swapping IdentityCalibrator for a fixed PlattCalibrator
curve changes calibrated outputs for the same raw input without callers
changing, and that IsotonicCalibrator round-trips a fitted curve.
"""

import logging
import sys

from kairos.decision.calibration import (
    CalibrationRegistry,
    IdentityCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
)
from kairos.logging_conf import setup_logging
from kairos.models import FeatureValue

logger = logging.getLogger(__name__)

MODEL_SLUG = "test/reader-model"


class VerificationError(Exception):
    """Raised when a calibration acceptance condition does not hold."""


def _check(label: str, condition: bool) -> None:
    """Assert one acceptance condition.

    Args:
        label: Human-readable name of the check.
        condition: The condition that must hold.

    Raises:
        VerificationError: If the condition is false.
    """
    if not condition:
        raise VerificationError(f"calibration check failed: {label}")
    logger.info("ok: %s", label)


def main() -> None:
    """Run every N5 acceptance check.

    Raises:
        VerificationError: If any check fails.
        kairos.decision.calibration.CalibrationError: If a curve cannot be
            constructed or applied (e.g. degenerate isotonic knots).
    """
    registry = CalibrationRegistry()
    raw = {
        "stakes": FeatureValue(value=0.8, reliability=0.9),
        "hesitation": FeatureValue(value=-0.5, reliability=0.6),
    }

    # Day one: unknown (signal, model) pairs fall back to identity pass-through.
    identity_out = registry.calibrate_all(raw, MODEL_SLUG)
    _check(
        "default registry is identity pass-through",
        identity_out == raw
        and registry.get("stakes", MODEL_SLUG).version() == IdentityCalibrator().version(),
    )

    # Hot-swap: same caller, same input — a fixed Platt curve changes the output.
    platt = PlattCalibrator(a=2.0, b=-1.0)
    registry.set("stakes", MODEL_SLUG, platt)
    platt_out = registry.calibrate_all(raw, MODEL_SLUG)
    _check(
        "swapping identity -> Platt changes calibrated value for same input",
        platt_out["stakes"].value != identity_out["stakes"].value
        and 0.0 < platt_out["stakes"].value < 1.0,
    )
    _check(
        "reliability passes through Platt unchanged",
        platt_out["stakes"].reliability == raw["stakes"].reliability,
    )
    _check(
        "unswapped signal still identity",
        platt_out["hesitation"] == raw["hesitation"],
    )
    _check(
        "curve versions are persistable and distinct",
        platt.version() != IdentityCalibrator().version()
        and registry.versions(MODEL_SLUG, ["stakes", "hesitation"])
        == {"stakes": platt.version(), "hesitation": "identity-v1"},
    )
    _check(
        "Platt version deterministic for identical params",
        PlattCalibrator(a=2.0, b=-1.0).version() == platt.version(),
    )

    # Isotonic round-trip: fit a monotone staircase and confirm the fitted
    # knots reproduce their own targets, and interior points interpolate.
    knots_x = [0.0, 0.25, 0.5, 0.75, 1.0]
    knots_y = [0.0, 0.1, 0.4, 0.85, 1.0]
    isotonic = IsotonicCalibrator(x=knots_x, y=knots_y)
    round_trip_ok = all(
        abs(isotonic.calibrate("stakes", FeatureValue(value=x)).value - y) < 1e-9
        for x, y in zip(knots_x, knots_y, strict=True)
    )
    _check("isotonic round-trips its fitted curve at every knot", round_trip_ok)

    mid = isotonic.calibrate("stakes", FeatureValue(value=0.6, reliability=0.7))
    _check(
        "isotonic interpolates between knots, reliability unchanged",
        0.4 < mid.value < 0.85 and mid.reliability == 0.7,
    )
    _check(
        "isotonic clips out-of-range raw values to curve endpoints",
        isotonic.calibrate("stakes", FeatureValue(value=-5.0)).value == 0.0
        and isotonic.calibrate("stakes", FeatureValue(value=5.0)).value == 1.0,
    )
    _check(
        "isotonic version deterministic for identical fit",
        IsotonicCalibrator(x=knots_x, y=knots_y).version() == isotonic.version(),
    )

    # Second hot-swap on the same registry key: outputs change again, caller
    # code above never changed.
    registry.set("stakes", MODEL_SLUG, isotonic)
    isotonic_out = registry.calibrate_all(raw, MODEL_SLUG)
    _check(
        "swapping Platt -> isotonic changes calibrated value again",
        isotonic_out["stakes"].value != platt_out["stakes"].value,
    )

    logger.info("all N5 calibration checks passed")


if __name__ == "__main__":
    setup_logging()
    try:
        main()
    except Exception:
        logger.exception("verification failed")
        sys.exit(1)
