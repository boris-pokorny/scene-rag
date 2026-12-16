"""Readers of settings out of an environment mapping, for the composition roots.

Every reader takes the mapping it reads, so a bootstrap decides whether that is the process
environment or a test's dictionary. An unset and an empty variable mean the same: not given.
"""

from collections.abc import Mapping


def require(environ: Mapping[str, str], name: str, hint: str) -> str:
    """Return the value of a required variable.

    Args:
        environ: Variables to read.
        name: The variable.
        hint: What to do about it, appended to the error.

    Raises:
        RuntimeError: Naming the variable, when it is unset or empty.
    """
    value = environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set. {hint}")
    return value


def optional_number(environ: Mapping[str, str], name: str) -> float | None:
    """Read an optional number; ``None`` when unset.

    Raises:
        ValueError: Naming the variable, when the value is not a number.
    """
    value = environ.get(name)
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"{name} must be a number, not {value!r}") from None


def optional_count(environ: Mapping[str, str], name: str, *, minimum: int) -> int | None:
    """Read an optional whole number of at least ``minimum``; ``None`` when unset.

    Raises:
        ValueError: Naming the variable, when the value is not such a number.
    """
    value = environ.get(name)
    if not value:
        return None
    message = f"{name} must be a whole number of at least {minimum}, not {value!r}"
    try:
        count = int(value)
    except ValueError:
        raise ValueError(message) from None
    if count < minimum:
        raise ValueError(message)
    return count
