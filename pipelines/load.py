"""Load the raw NHTSA complaint and recall files into DataFrames with named columns.

Both files are tab-delimited with no header row, so the column names come from
NHTSA's published layouts (CMPL.txt and RCL.txt).
"""

import csv
from pathlib import Path

import pandas as pd

COMPLAINT_COLUMNS = [
    "CMPLID",
    "ODINO",
    "MFR_NAME",
    "MAKETXT",
    "MODELTXT",
    "YEARTXT",
    "CRASH",
    "FAILDATE",
    "FIRE",
    "INJURED",
    "DEATHS",
    "COMPDESC",
    "CITY",
    "STATE",
    "VIN",
    "DATEA",
    "LDATE",
    "MILES",
    "OCCURENCES",
    "CDESCR",
    "CMPL_TYPE",
    "POLICE_RPT_YN",
    "PURCH_DT",
    "ORIG_OWNER_YN",
    "ANTI_BRAKES_YN",
    "CRUISE_CONT_YN",
    "NUM_CYLS",
    "DRIVE_TRAIN",
    "FUEL_SYS",
    "FUEL_TYPE",
    "TRANS_TYPE",
    "VEH_SPEED",
    "DOT",
    "TIRE_SIZE",
    "LOC_OF_TIRE",
    "TIRE_FAIL_TYPE",
    "ORIG_EQUIP_YN",
    "MANUF_DT",
    "SEAT_TYPE",
    "RESTRAINT_TYPE",
    "DEALER_NAME",
    "DEALER_TEL",
    "DEALER_CITY",
    "DEALER_STATE",
    "DEALER_ZIP",
    "PROD_TYPE",
    "REPAIRED_YN",
    "MEDICAL_ATTN",
    "VEHICLES_TOWED_YN",
    "STATE_OF_INCIDENT",
    "VEHICLE_OPERATOR",
]

RECALL_COLUMNS = [
    "RECORD_ID",
    "CAMPNO",
    "MAKETXT",
    "MODELTXT",
    "YEARTXT",
    "MFGCAMPNO",
    "COMPNAME",
    "MFGNAME",
    "BGMAN",
    "ENDMAN",
    "RCLTYPECD",
    "POTAFF",
    "ODATE",
    "INFLUENCED_BY",
    "MFGTXT",
    "RCDATE",
    "DATEA",
    "RPNO",
    "FMVSS",
    "DESC_DEFECT",
    "CONEQUENCE_DEFECT",
    "CORRECTIVE_ACTION",
    "NOTES",
    "RCL_CMPT_ID",
    "MFR_COMP_NAME",
    "MFR_COMP_DESC",
    "MFR_COMP_PTNO",
    "DO_NOT_DRIVE",
    "PARK_OUTSIDE",
]


def _read_tab_file(path: Path, columns: list[str], nrows: int | None) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="\t",
        quoting=csv.QUOTE_NONE,
        header=None,
        names=columns,
        dtype=str,
        encoding="latin-1",
        on_bad_lines="warn",
        nrows=nrows,
    )


def load_complaints(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """Read FLAT_CMPL.txt. Pass nrows to load only the first rows."""
    return _read_tab_file(Path(path), COMPLAINT_COLUMNS, nrows)


def load_recalls(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """Read FLAT_RCL_POST_2010.txt. Pass nrows to load only the first rows."""
    return _read_tab_file(Path(path), RECALL_COLUMNS, nrows)


INVESTIGATION_COLUMNS = [
    "ACTION_NUMBER", "MAKE", "MODEL", "YEAR", "COMPNAME", "MFR_NAME", "ODATE",
    "CDATE", "CAMPNO", "SUBJECT", "SUMMARY",
]  # fmt: skip


def load_investigations(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """Read FLAT_INV.txt (NHTSA defect investigations; layout in INV.txt)."""
    return _read_tab_file(Path(path), INVESTIGATION_COLUMNS, nrows)
