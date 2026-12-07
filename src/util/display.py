import numpy as np


def format_value(value, precision: int | None = None) -> str:
    """Format a single value compactly (floats via %g, arrays on one line)."""
    if isinstance(value, np.ndarray):
        return np.array2string(value.squeeze(), precision=precision, suppress_small=True, separator=", ")
    if isinstance(value, (float, np.floating)):
        return f"{value:g}"
    return str(value)


def format_repr(name: str, fields: dict) -> str:
    """One-line representation."""
    # Floats and arrays get compact formatting; everything else (strings, nested
    # objects) uses repr so strings are quoted and objects stay on one line.
    args = ", ".join(
        f"{key}={format_value(value)}" if isinstance(value, (float, np.floating, np.ndarray))
        else f"{key}={value!r}"
        for key, value in fields.items()
    )
    return f"{name}({args})"


def format_block(
        title: str,
        fields: dict,
        subtitle: str | None = None,
        precision: int | None = None
    ) -> str:
    """Multi-line representation with aligned labels."""
    header = f"{title} - {subtitle}" if subtitle else title
    if not fields:
        return header

    width = max(len(label) for label in fields)
    lines = [f"  {label:<{width}} : {format_value(value, precision)}" for label, value in fields.items()]
    return "\n".join([header, *lines])
