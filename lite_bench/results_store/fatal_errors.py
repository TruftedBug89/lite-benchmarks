"""Fatal provider-error detection patterns."""

FATAL_PATTERNS = (
    "invalid_api_key",
    "invalid api key",
    "authentication_error",
    "authenticationerror",
    "unauthorized",
    "account_deactivated",
    "model_not_found",
    "not_found_error",
    "payment_required",
    "insufficient_quota",
    "credit balance is too low",
)


def is_fatal_error(exc: Exception) -> bool:
    """Return True if an exception indicates an unrecoverable model/account failure."""
    err_str = str(exc).lower()
    return any(pattern in err_str for pattern in FATAL_PATTERNS)
