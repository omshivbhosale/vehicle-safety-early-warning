"""Normalize vehicle make names so the same make is counted once."""

import re

# Known spelling variants, mapped to one canonical name.
# Keys are already trimmed and uppercase.
MAKE_MAP = {
    "MERCEDES BENZ": "MERCEDES-BENZ",
    "MERCEDES": "MERCEDES-BENZ",
    "CHEVROLET TRUCK": "CHEVROLET",
}

# Values in the make column that are not vehicle makes at all.
NOT_A_MAKE = {
    "CUSTOM AND COMMERCIAL",
    "MERCEDES-BENZ BRAKE FLUID",
}


def normalize_make(raw: object) -> str | None:
    """Return a cleaned make name, or None if the value is missing or not a real make.

    Pandas reads empty cells as NaN (a float), so anything that isn't text is treated as missing.
    """
    if not isinstance(raw, str):
        return None
    name = re.sub(r"\s+", " ", raw).strip().upper()
    if not name or name in NOT_A_MAKE:
        return None
    return MAKE_MAP.get(name, name)
