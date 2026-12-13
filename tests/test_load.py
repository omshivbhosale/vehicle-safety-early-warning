from pathlib import Path

from pipelines.load import (
    COMPLAINT_COLUMNS,
    RECALL_COLUMNS,
    load_complaints,
    load_recalls,
)


def test_column_counts_match_nhtsa_layouts():
    assert len(COMPLAINT_COLUMNS) == 51
    assert len(RECALL_COLUMNS) == 29


def _write_row(path: Path, fields: dict[int, str], n_fields: int) -> Path:
    values = [""] * n_fields
    for index, value in fields.items():
        values[index] = value
    path.write_text("\t".join(values) + "\n", encoding="latin-1")
    return path


def test_load_complaints_names_columns(tmp_path):
    path = _write_row(
        tmp_path / "cmpl.txt",
        {0: "1", 3: "FORD", 4: "THUNDERBIRD", 5: "1992", 11: "ENGINE:COOLING"},
        n_fields=51,
    )
    df = load_complaints(path)

    assert df.shape == (1, 51)
    assert df.loc[0, "MAKETXT"] == "FORD"
    assert df.loc[0, "MODELTXT"] == "THUNDERBIRD"
    assert df.loc[0, "COMPDESC"] == "ENGINE:COOLING"


def test_load_recalls_names_columns(tmp_path):
    path = _write_row(
        tmp_path / "rcl.txt",
        {0: "81716", 1: "10V610000", 2: "ALTEC", 6: "EQUIPMENT"},
        n_fields=29,
    )
    df = load_recalls(path)

    assert df.shape == (1, 29)
    assert df.loc[0, "CAMPNO"] == "10V610000"
    assert df.loc[0, "COMPNAME"] == "EQUIPMENT"


def test_nrows_limits_rows(tmp_path):
    path = tmp_path / "cmpl.txt"
    row = "\t".join([""] * 51) + "\n"
    path.write_text(row * 3, encoding="latin-1")

    assert len(load_complaints(path, nrows=2)) == 2
