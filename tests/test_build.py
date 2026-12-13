import pandas as pd

from pipelines.build import data_quality_report


def _sample():
    return pd.DataFrame(
        {
            "CMPLID": ["1", "2", "2", "3"],
            "MAKE": ["FORD", "FORD", "FORD", "KIA"],
            "MODEL": ["F150", "F150", "F150", "SEPHIA"],
            "YEAR": [2000.0, 2000.0, 2000.0, None],
            "COMPONENT": ["AIR BAGS", "AIR BAGS", "AIR BAGS", "ENGINE"],
            "FAILDATE_DT": pd.to_datetime(
                ["2005-01-03", "2005-01-04", None, "2005-01-12"]
            ),
        }
    )


def test_data_quality_report_counts_rows_and_duplicates():
    report = data_quality_report(_sample())

    assert report["rows"] == 4
    assert report["duplicate_CMPLID"] == 1
    assert report["missing_share"]["FAILDATE_DT"] == 0.25
    assert report["failure_date_min"] == "2005-01-03"
    assert report["failure_date_max"] == "2005-01-12"


def test_build_writes_the_cleaned_table(tmp_path):
    from pipelines.build import build
    from pipelines.load import COMPLAINT_COLUMNS

    row = {name: "" for name in COMPLAINT_COLUMNS}
    row.update(
        CMPLID="1", ODINO="10", MAKETXT="FORD", MODELTXT="F150", YEARTXT="2004",
        COMPDESC="AIR BAGS:FRONTAL", FAILDATE="20050103", DATEA="20050110", CDESCR="airbag",
    )  # fmt: skip
    raw = tmp_path / "FLAT_CMPL.txt"
    raw.write_text("\t".join(row[name] for name in COMPLAINT_COLUMNS) + "\n")

    report = build(raw, tmp_path / "clean.parquet")
    saved = pd.read_parquet(tmp_path / "clean.parquet")
    assert report["rows"] == 1
    assert saved.loc[0, "COMPONENT"] == "AIR BAGS"
