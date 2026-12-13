"""Clean the raw NHTSA complaint columns into analysis-ready values."""

import pandas as pd

from pipelines.normalize import normalize_make

MIN_PLAUSIBLE_DATE = pd.Timestamp("1980-01-01")
PLACEHOLDER_DATE = pd.Timestamp("1969-12-31")


def parse_nhtsa_date(values: pd.Series) -> pd.Series:
    """Parse YYYYMMDD text into dates.

    Blank or invalid values become missing, and so do dates before 1980 or after
    today, which are typing errors in the source (for example year 0003 or 2203).
    The date 1969-12-31 is a default value in the source, so it is also treated as missing.
    """
    parsed = pd.to_datetime(values.str.strip(), format="%Y%m%d", errors="coerce")
    too_early = parsed < MIN_PLAUSIBLE_DATE
    too_late = parsed > pd.Timestamp.today().normalize()
    placeholder = parsed == PLACEHOLDER_DATE
    return parsed.mask(too_early | too_late | placeholder)


def top_level_component(values: pd.Series) -> pd.Series:
    """Keep the part before the first colon, e.g. 'ENGINE:COOLING' -> 'ENGINE'."""
    return values.str.split(":").str[0].str.strip()


def clean_complaints(df: pd.DataFrame) -> pd.DataFrame:
    """Add cleaned columns to a complaints DataFrame and return it.

    Adds: MAKE, MODEL, YEAR, COMPONENT, FAILDATE_DT, LDATE_DT.
    Rows are kept, even when a value is missing.
    """
    out = df.copy()
    out["MAKE"] = out["MAKETXT"].map(normalize_make)
    out["MODEL"] = out["MODELTXT"].str.strip().str.upper()
    years = pd.to_numeric(out["YEARTXT"].str.strip(), errors="coerce")
    out["YEAR"] = years.where(years != 9999)
    out["COMPONENT"] = top_level_component(out["COMPDESC"])
    out["FAILDATE_DT"] = parse_nhtsa_date(out["FAILDATE"])
    out["LDATE_DT"] = parse_nhtsa_date(out["LDATE"])
    return out


def clean_recalls(df: pd.DataFrame) -> pd.DataFrame:
    """Add cleaned MAKE, MODEL, and YEAR columns to a recalls DataFrame and return it.

    Rows are kept, even when a value is missing.
    """
    out = df.copy()
    out["MAKE"] = out["MAKETXT"].map(normalize_make)
    out["MODEL"] = out["MODELTXT"].str.strip().str.upper()
    years = pd.to_numeric(out["YEARTXT"].str.strip(), errors="coerce")
    out["YEAR"] = years.where(years != 9999)
    return out
