"""NHANES 2011-2018 cohort construction.

Builds an adult cohort with four feature modalities and a diabetes label.
The label is derived from HbA1c and self-report, so no glycemic variable
(HbA1c, glucose, diabetes medication) is ever allowed in the feature set.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

CYCLES = {"G": "2011", "H": "2013", "I": "2015", "J": "2017"}
COMPONENTS = ["DEMO", "BMX", "BPX", "GHB", "DIQ", "TCHOL", "HDL", "BIOPRO", "CBC",
              "ALB_CR", "MCQ", "BPQ", "FSQ", "HIQ", "SMQ", "ALQ", "PAQ", "SLQ"]

MODALITIES = {
    "clinical": ["age", "sex", "bmi", "waist", "sbp", "dbp", "famhx", "htn_dx", "hchol_dx"],
    "lab": ["tchol", "hdl", "trig", "creat", "alt", "ast", "ggt", "uric", "albumin",
            "wbc", "hgb", "plt", "acr"],
    "lifestyle": ["smoker", "alcohol", "pa_vig_work", "pa_mod_work", "pa_vig_rec",
                  "pa_mod_rec", "sleep_h"],
    "sdoh": ["income_ratio", "education", "marital", "born_us", "hh_size",
             "food_insec", "insured"],
}
FORBIDDEN = {"hba1c", "glucose", "insulin", "diabetes_pills", "diq010"}
RACE_LABELS = {1: "Hispanic", 2: "Hispanic", 3: "White", 4: "Black", 6: "Asian", 7: "Other"}


def _url(comp: str, cyc: str) -> str:
    return f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{CYCLES[cyc]}/DataFiles/{comp}_{cyc}.xpt"


def download() -> None:
    """Fetch the NHANES transport files that are not already cached."""
    import urllib.request
    RAW.mkdir(parents=True, exist_ok=True)
    for cyc in CYCLES:
        for comp in COMPONENTS:
            f = RAW / f"{comp}_{cyc}.xpt"
            if f.exists() and f.stat().st_size > 5000:
                continue
            urllib.request.urlretrieve(_url(comp, cyc), f)


def _read(comp: str, cyc: str) -> pd.DataFrame:
    return pd.read_sas(RAW / f"{comp}_{cyc}.xpt", format="xport").set_index("SEQN")


def _clean_cat(s: pd.Series, bad=(7, 9, 77, 99, 777, 999)) -> pd.Series:
    return s.where(~s.isin(bad))


def _yes_no(s: pd.Series) -> pd.Series:
    """NHANES 1=yes, 2=no, other codes (refused / don't know) -> NaN."""
    return s.map({1.0: 1.0, 2.0: 0.0})


def _cycle(cyc: str) -> pd.DataFrame:
    t = {c: _read(c, cyc) for c in COMPONENTS}
    d = t["DEMO"]
    out = pd.DataFrame(index=d.index)
    out["cycle"] = cyc
    out["age"] = d["RIDAGEYR"]
    out["sex"] = (d["RIAGENDR"] == 2).astype(float)  # 1 = female
    out["race_code"] = d["RIDRETH3"]
    out["pregnant"] = (d["RIDEXPRG"] == 1).astype(int)
    out["education"] = _clean_cat(d["DMDEDUC2"])
    out["income_ratio"] = d["INDFMPIR"]
    out["marital"] = _clean_cat(d["DMDMARTL"])
    out["born_us"] = _yes_no(d["DMDBORN4"])
    out["hh_size"] = d["DMDHHSIZ"]

    out["bmi"] = t["BMX"]["BMXBMI"]
    out["waist"] = t["BMX"]["BMXWAIST"]
    bp = t["BPX"]
    out["sbp"] = bp[["BPXSY1", "BPXSY2", "BPXSY3"]].replace(0, np.nan).mean(axis=1)
    out["dbp"] = bp[["BPXDI1", "BPXDI2", "BPXDI3"]].replace(0, np.nan).mean(axis=1)
    out["famhx"] = _yes_no(t["MCQ"]["MCQ300C"])
    out["htn_dx"] = _yes_no(t["BPQ"]["BPQ020"])
    out["hchol_dx"] = _yes_no(t["BPQ"]["BPQ080"])

    out["tchol"] = t["TCHOL"]["LBXTC"]
    out["hdl"] = t["HDL"]["LBDHDD"]
    bio = t["BIOPRO"]
    out["trig"] = bio["LBXSTR"]
    out["creat"] = bio["LBXSCR"]
    out["alt"] = bio["LBXSATSI"]
    out["ast"] = bio["LBXSASSI"]
    out["ggt"] = bio["LBXSGTSI"]
    out["uric"] = bio["LBXSUA"]
    out["albumin"] = bio["LBXSAL"]
    out["wbc"] = t["CBC"]["LBXWBCSI"]
    out["hgb"] = t["CBC"]["LBXHGB"]
    out["plt"] = t["CBC"]["LBXPLTSI"]
    out["acr"] = np.log1p(t["ALB_CR"]["URDACT"])

    out["smoker"] = _yes_no(t["SMQ"]["SMQ020"])
    alq = t["ALQ"]
    out["alcohol"] = _yes_no(alq["ALQ101"] if "ALQ101" in alq else alq["ALQ111"])
    paq = t["PAQ"]
    out["pa_vig_work"] = _yes_no(paq["PAQ605"])
    out["pa_mod_work"] = _yes_no(paq["PAQ620"])
    out["pa_vig_rec"] = _yes_no(paq["PAQ650"])
    out["pa_mod_rec"] = _yes_no(paq["PAQ665"])
    slq = t["SLQ"]
    sleep = slq["SLD010H"] if "SLD010H" in slq else slq["SLD012"]
    out["sleep_h"] = sleep.where(sleep < 25)
    fs = t["FSQ"]["FSDAD"]
    out["food_insec"] = (fs.where(fs.isin([1, 2, 3, 4])) > 1).astype(float).where(fs.isin([1, 2, 3, 4]))
    out["insured"] = _yes_no(t["HIQ"]["HIQ011"])

    # label sources (kept out of the feature set)
    out["hba1c"] = t["GHB"]["LBXGH"]
    out["diq010"] = t["DIQ"]["DIQ010"]
    return out


def build_cohort(force: bool = False) -> pd.DataFrame:
    """Return the analysis cohort; cached to data/processed/cohort.csv."""
    PROC.mkdir(parents=True, exist_ok=True)
    f = PROC / "cohort.csv"
    if f.exists() and not force:
        return pd.read_csv(f, index_col=0)
    download()
    df = pd.concat([_cycle(c) for c in CYCLES])
    n0 = len(df)
    log = {"all participants": n0}
    df = df[df["age"] >= 20]; log["adults >=20"] = len(df)
    df = df[df["pregnant"] == 0]; log["not pregnant"] = len(df)
    df = df[df["hba1c"].notna()]; log["HbA1c measured"] = len(df)
    df = df[df["race_code"].isin(RACE_LABELS)]; log["valid race/ethnicity"] = len(df)
    df["diabetes"] = ((df["diq010"] == 1) | (df["hba1c"] >= 6.5)).astype(int)
    df["race"] = df["race_code"].map(RACE_LABELS)
    df["low_income"] = (df["income_ratio"] < 1.3).astype(float).where(df["income_ratio"].notna())
    # drop participants lacking too many measurements (more than half of features)
    feats = [c for m in MODALITIES.values() for c in m]
    keep = df[feats].isna().mean(axis=1) <= 0.5
    df = df[keep]; log["<=50% features missing"] = len(df)
    df = df.drop(columns=["pregnant", "race_code"])
    pd.Series(log).to_csv(PROC / "cohort_flow.csv", header=["n"])
    df.to_csv(f)
    return df


def feature_columns() -> dict[str, list[str]]:
    cols = {m: list(v) for m, v in MODALITIES.items()}
    assert not (set(c for v in cols.values() for c in v) & FORBIDDEN)
    return cols


if __name__ == "__main__":
    d = build_cohort(force=True)
    print(d.shape, d["diabetes"].mean())
    print(d.groupby("race")["diabetes"].agg(["size", "mean"]))
