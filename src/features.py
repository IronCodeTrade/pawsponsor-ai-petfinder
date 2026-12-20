"""Leak-free feature engineering for PawSponsor AI.

Designed for PetFinder.my Adoption Prediction starter data (14,993 profiles)
and real-time inference on fresh pet listings with zero external API calls.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

URGENT_KEYWORDS = [
    "urgent", "injured", "injury", "wound", "accident", "hit by car",
    "stray", "abandon", "abandoned", "rescued", "rescue", "shelter",
    "vet", "surgery", "medical", "sick", "parvo", "fip", "mange",
    "blind", "disabled", "senior", "old", "foster", "boarding", "euthan",
]

POSITIVE_KEYWORDS = [
    "friendly", "playful", "loving", "sweet", "gentle", "cute",
    "trained", "toilet", "litter", "healthy", "active", "affectionate",
    "vaccinated", "spayed", "neutered", "sterilized", "dewormed",
]

MIXED_BREED_IDS = {307, 266, 265, 264, 299}  # Mixed Breed / Domestic Short/Medium/Long Hair


def clean_description(text: object) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).strip()
    return re.sub(r"\s+", " ", s)


class PetTabularFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transforms raw PetFinder pet attributes into rich, leak-free tabular features.

    All statistics (e.g. breed/state frequencies) are learned strictly on the
    training fold inside fit() to prevent any cross-validation leakage.
    """

    def __init__(self) -> None:
        self.breed1_freq_: dict[int, float] = {}
        self.state_freq_: dict[int, float] = {}
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, y=None) -> "PetTabularFeatureEngineer":
        n = max(len(X), 1)
        self.breed1_freq_ = (X["Breed1"].value_counts() / n).to_dict()
        self.state_freq_ = (X["State"].value_counts() / n).to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(index=X.index)

        # Core demographics
        df["Type"] = pd.to_numeric(X["Type"], errors="coerce").fillna(1).astype(float)
        age = pd.to_numeric(X["Age"], errors="coerce").fillna(12).clip(lower=0, upper=255).astype(float)
        df["Age"] = age
        df["LogAge"] = np.log1p(age)
        df["IsBaby_le3m"] = (age <= 3).astype(float)
        df["IsYoung_4to12m"] = ((age > 3) & (age <= 12)).astype(float)
        df["IsAdult_13to60m"] = ((age > 12) & (age <= 60)).astype(float)
        df["IsSenior_gt60m"] = (age > 60).astype(float)

        # Breed & purity
        b1 = pd.to_numeric(X["Breed1"], errors="coerce").fillna(307).astype(int)
        b2 = pd.to_numeric(X["Breed2"], errors="coerce").fillna(0).astype(int)
        df["Breed1"] = b1.astype(float)
        df["HasSecondBreed"] = (b2 > 0).astype(float)
        df["IsMixedBreed"] = ((b1.isin(MIXED_BREED_IDS)) | (b2 > 0)).astype(float)
        df["Breed1Freq"] = b1.map(self.breed1_freq_).fillna(0.0).astype(float)

        # Physical traits
        df["Gender"] = pd.to_numeric(X["Gender"], errors="coerce").fillna(3).astype(float)
        df["MaturitySize"] = pd.to_numeric(X["MaturitySize"], errors="coerce").fillna(2).astype(float)
        df["FurLength"] = pd.to_numeric(X["FurLength"], errors="coerce").fillna(1).astype(float)
        c1 = pd.to_numeric(X["Color1"], errors="coerce").fillna(1).astype(int)
        c2 = pd.to_numeric(X["Color2"], errors="coerce").fillna(0).astype(int)
        c3 = pd.to_numeric(X["Color3"], errors="coerce").fillna(0).astype(int)
        df["Color1"] = c1.astype(float)
        df["NumColors"] = ((c1 > 0).astype(int) + (c2 > 0).astype(int) + (c3 > 0).astype(int)).astype(float)
        df["IsBlackPrimary"] = (c1 == 1).astype(float)

        # Medical & care readiness (1=Yes, 2=No, 3=Not Sure)
        vacc = pd.to_numeric(X["Vaccinated"], errors="coerce").fillna(3).astype(int)
        deworm = pd.to_numeric(X["Dewormed"], errors="coerce").fillna(3).astype(int)
        steril = pd.to_numeric(X["Sterilized"], errors="coerce").fillna(3).astype(int)
        health = pd.to_numeric(X["Health"], errors="coerce").fillna(1).astype(int)

        df["Vaccinated"] = vacc.astype(float)
        df["Dewormed"] = deworm.astype(float)
        df["Sterilized"] = steril.astype(float)
        df["Health"] = health.astype(float)
        df["HasInjury"] = (health > 1).astype(float)
        df["MedicalCompletedCount"] = (
            (vacc == 1).astype(int) + (deworm == 1).astype(int) + (steril == 1).astype(int)
        ).astype(float)
        df["MedicalUnknownCount"] = (
            (vacc == 3).astype(int) + (deworm == 3).astype(int) + (steril == 3).astype(int)
        ).astype(float)
        # Age-medical interaction (resolves Simpson's paradox!)
        df["Age_x_Sterilized"] = df["LogAge"] * (steril == 1).astype(float)
        df["Adult_Unsterilized"] = ((age >= 6) & (steril != 1)).astype(float)
        df["Dog_x_LogAge"] = (df["Type"] == 1).astype(float) * df["LogAge"]

        # Listing & logistics
        qty = pd.to_numeric(X["Quantity"], errors="coerce").fillna(1).clip(lower=1).astype(float)
        fee = pd.to_numeric(X["Fee"], errors="coerce").fillna(0).clip(lower=0).astype(float)
        photos = pd.to_numeric(X["PhotoAmt"], errors="coerce").fillna(0).clip(lower=0).astype(float)
        videos = pd.to_numeric(X["VideoAmt"], errors="coerce").fillna(0).clip(lower=0).astype(float)
        state = pd.to_numeric(X["State"], errors="coerce").fillna(41326).astype(int)

        df["Quantity"] = qty
        df["IsGroupListing"] = (qty > 1).astype(float)
        df["Fee"] = fee
        df["LogFee"] = np.log1p(fee)
        df["IsFree"] = (fee == 0).astype(float)
        df["PhotoAmt"] = photos
        df["LogPhotoAmt"] = np.log1p(photos)
        df["HasNoPhotos"] = (photos == 0).astype(float)
        df["HasMultiplePhotos"] = (photos >= 3).astype(float)
        df["VideoAmt"] = videos
        df["HasVideo"] = (videos > 0).astype(float)
        df["State"] = state.astype(float)
        df["StateFreq"] = state.map(self.state_freq_).fillna(0.0).astype(float)
        df["IsKlangValley"] = state.isin({41326, 41401}).astype(float)

        # Name & Description signals (cheap, fast, zero LLM cost)
        names = X["Name"].fillna("").astype(str).str.strip()
        df["HasName"] = ((names.str.len() > 0) & (~names.str.lower().isin({"no name", "noname", "unnamed", "none"}))).astype(float)
        df["NameLen"] = names.str.len().clip(upper=50).astype(float)

        descs = X["Description"].map(clean_description)
        descs_lower = descs.str.lower()
        df["DescCharLen"] = descs.str.len().clip(upper=5000).astype(float)
        df["LogDescCharLen"] = np.log1p(df["DescCharLen"])
        df["DescWordCount"] = descs.str.split().str.len().astype(float)
        df["HasEmptyDesc"] = (df["DescCharLen"] < 10).astype(float)
        df["DescUpperRatio"] = descs.map(
            lambda s: sum(1 for c in s if c.isupper()) / max(len(s), 1)
        ).astype(float)
        df["DescExclamCount"] = descs.str.count("!").clip(upper=20).astype(float)
        df["UrgentKeywordHits"] = descs_lower.map(
            lambda s: sum(1 for kw in URGENT_KEYWORDS if kw in s)
        ).astype(float)
        df["PositiveKeywordHits"] = descs_lower.map(
            lambda s: sum(1 for kw in POSITIVE_KEYWORDS if kw in s)
        ).astype(float)

        self.feature_names_ = list(df.columns)
        return df


def extract_clean_text(X: pd.DataFrame) -> pd.Series:
    """Extracts cleaned text series for TF-IDF vectorization."""
    names = X["Name"].fillna("").astype(str).str.strip()
    descs = X["Description"].map(clean_description)
    return (names + " " + descs).str.strip()
