import math

from pipelines.normalize import normalize_make


def test_merges_spacing_variants():
    assert normalize_make("MERCEDES BENZ") == "MERCEDES-BENZ"
    assert normalize_make("MERCEDES-BENZ") == "MERCEDES-BENZ"


def test_trims_and_uppercases():
    assert normalize_make("  ford ") == "FORD"


def test_keeps_separate_brands():
    assert normalize_make("MITSUBISHI FUSO") == "MITSUBISHI FUSO"
    assert normalize_make("MERCEDES-MAYBACH") == "MERCEDES-MAYBACH"


def test_drops_non_makes():
    assert normalize_make("CUSTOM AND COMMERCIAL") is None
    assert normalize_make("") is None


def test_treats_missing_values_as_none():
    assert normalize_make(None) is None
    assert normalize_make(math.nan) is None
