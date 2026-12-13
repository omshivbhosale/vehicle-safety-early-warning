import pandas as pd

from pipelines.clean import (
    clean_complaints,
    clean_recalls,
    parse_nhtsa_date,
    top_level_component,
)


def test_parse_nhtsa_date_handles_blanks_and_bad_values():
    values = pd.Series(
        [
            "19941222",
            "",
            None,
            "not-a-date",
            "00031020",
            "22030726",
            "19691231",
            "19750101",
        ]
    )
    out = parse_nhtsa_date(values)

    assert out.iloc[0] == pd.Timestamp("1994-12-22")
    assert out.iloc[1:].isna().all()
    assert out.iloc[4:].isna().all()


def test_top_level_component_keeps_first_part():
    values = pd.Series(
        ["ENGINE AND ENGINE COOLING:COOLING SYSTEM:RADIATOR ASSEMBLY", "AIR BAGS", None]
    )
    out = top_level_component(values)

    assert out.iloc[0] == "ENGINE AND ENGINE COOLING"
    assert out.iloc[1] == "AIR BAGS"
    assert pd.isna(out.iloc[2])


def test_clean_complaints_adds_cleaned_columns():
    df = pd.DataFrame(
        {
            "MAKETXT": ["mercedes benz", "ford"],
            "MODELTXT": [" c300 ", "thunderbird"],
            "YEARTXT": ["2005", "9999"],
            "COMPDESC": ["ELECTRICAL SYSTEM:BATTERY", "AIR BAGS"],
            "FAILDATE": ["20050101", ""],
            "LDATE": ["20050115", "20050201"],
        }
    )
    out = clean_complaints(df)

    assert out.loc[0, "MAKE"] == "MERCEDES-BENZ"
    assert out.loc[0, "MODEL"] == "C300"
    assert out.loc[0, "YEAR"] == 2005
    assert pd.isna(out.loc[1, "YEAR"])
    assert out.loc[0, "COMPONENT"] == "ELECTRICAL SYSTEM"
    assert out.loc[0, "FAILDATE_DT"] == pd.Timestamp("2005-01-01")
    assert pd.isna(out.loc[1, "FAILDATE_DT"])
    assert len(out) == 2


def test_clean_recalls_adds_make_model_year():
    df = pd.DataFrame(
        {
            "MAKETXT": ["MERCEDES BENZ", "CARRIAGE"],
            "MODELTXT": [" c300 ", "cameo"],
            "YEARTXT": ["2005", "9999"],
        }
    )
    out = clean_recalls(df)

    assert out.loc[0, "MAKE"] == "MERCEDES-BENZ"
    assert out.loc[0, "MODEL"] == "C300"
    assert out.loc[0, "YEAR"] == 2005
    assert out.loc[1, "MODEL"] == "CAMEO"
    assert pd.isna(out.loc[1, "YEAR"])
    assert len(out) == 2
