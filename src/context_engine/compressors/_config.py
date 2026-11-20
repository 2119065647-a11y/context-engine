from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from ..errors import InputValidationError

ConfigT = TypeVar("ConfigT", bound=BaseModel)


def load_scoring_config(config_type: type[ConfigT], raw: Any) -> ConfigT:
    """Build a scoring config from the optional ``scoring`` payload field."""
    if raw is None:
        return config_type()
    if isinstance(raw, config_type):
        return raw
    if not isinstance(raw, dict):
        raise InputValidationError(
            error_code="invalid_scoring",
            message="Field 'scoring' must be an object.",
            hint="Pass scoring options as a JSON object, e.g. {\"boost_terms\": [\"refund\"]}.",
        )
    try:
        return config_type.model_validate(raw)
    except ValidationError as exc:
        raise InputValidationError(
            error_code="invalid_scoring",
            message="Field 'scoring' contains unsupported or invalid options.",
            hint=f"Allowed options: {', '.join(config_type.model_fields)}.",
            details={"errors": exc.errors(include_url=False, include_context=False)},
        ) from exc
