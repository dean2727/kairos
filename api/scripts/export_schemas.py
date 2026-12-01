"""Export the browser-facing Pydantic schemas as JSON Schema.

The frontend's TypeScript types are generated from these files, so the wire
contract has one definition instead of two that drift:

    cd api && uv run python scripts/export_schemas.py
    cd src && bun run generate:types
"""

import json
import logging
import sys
from pathlib import Path

from pydantic import BaseModel

from kairos.agent.messages import AgentStateMessage, PushToTalkMessage
from kairos.logging_conf import setup_logging
from kairos.service.mirror_schemas import (
    AnnotateRequest,
    MirrorFact,
    MirrorRefreshState,
    MirrorResponse,
    MirrorTrait,
    TapeResponse,
)
from kairos.service.schemas import (
    AuthUser,
    ConversationDetail,
    ConversationList,
    GoogleSignInRequest,
    HealthResponse,
    SessionRequest,
    SessionResponse,
    SignInResponse,
)

logger = logging.getLogger(__name__)

# Written relative to the repo root so both sides of the codegen agree.
_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "src" / "lib" / "schemas"

_MODELS: tuple[type[BaseModel], ...] = (
    SessionRequest,
    SessionResponse,
    HealthResponse,
    PushToTalkMessage,
    AgentStateMessage,
    # N13 — the Mirror. Nested models ride along in each schema's $defs.
    MirrorResponse,
    MirrorFact,
    MirrorTrait,
    AnnotateRequest,
    TapeResponse,
    MirrorRefreshState,
    # Conversation history. Items and turns ride along in $defs.
    ConversationList,
    ConversationDetail,
    # Google SSO.
    GoogleSignInRequest,
    SignInResponse,
    AuthUser,
)


def export(output_dir: Path = _OUTPUT_DIR) -> list[Path]:
    """Write one JSON Schema file per browser-facing model.

    Args:
        output_dir: Directory the schemas are written to.

    Returns:
        The written paths, in export order.

    Raises:
        OSError: If the directory cannot be created or a file cannot be written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for model in _MODELS:
        path = output_dir / f"{model.__name__}.json"
        schema = model.model_json_schema()
        path.write_text(json.dumps(schema, indent=2) + "\n")
        written.append(path)
        logger.info("wrote %s", path.relative_to(output_dir.parents[2]))
    return written


def main() -> int:
    """Export every schema.

    Returns:
        Process exit code: 0 on success, 1 if a file could not be written.

    Raises:
        OSError: Propagated after logging when the write fails.
    """
    setup_logging()
    try:
        export()
    except OSError:
        logger.exception("schema export failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
