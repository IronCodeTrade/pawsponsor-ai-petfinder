"""PawSponsor AI — Live Digital Fundraising Web Application & Embeddable Widget.

Built for PetFinder.my - AI Fur Good (Kaggle Hackathon).
Zero paid LLM/VLM APIs: runs 100% on local CPU (<35ms/request) using the
trained scikit-learn ensemble exported from our Kaggle Notebook.
All payment and sponsor-match hooks are explicitly SANDBOX / SIMULATED.
"""
from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.care_economics import AntiAbuseGuard, compute_unit_economics, estimate_care_plan
from src.photo_advisor import analyze_pet_photo

ART_DIR = ROOT / "artifacts"
STATIC_DIR = ROOT / "src" / "static"
MODEL_PATH = ART_DIR / "pawsponsor_model.joblib"
METRICS_PATH = ART_DIR / "model_metrics.json"
FEATURED_PATH = ART_DIR / "featured_pets.json"

app = FastAPI(
    title="PawSponsor AI — PetFinder.my Digital Fundraising Engine",
    version="1.0.0",
    description="Zero-API-cost ML micro-sponsorship engine for animal shelters and rescuers.",
)

_MODEL = None
_METRICS: dict[str, Any] = {}
_FEATURED_PETS: list[dict[str, Any]] = []
_DONATION_LEDGER: list[dict[str, Any]] = []
_GUARD = AntiAbuseGuard(max_requests_per_min=60)


def load_artifacts() -> None:
    global _MODEL, _METRICS, _FEATURED_PETS
    if _MODEL is None and MODEL_PATH.exists():
        import src.train  # noqa: F401
        _MODEL = joblib.load(MODEL_PATH)
    if not _METRICS and METRICS_PATH.exists():
        _METRICS = json.loads(METRICS_PATH.read_text())
    if not _FEATURED_PETS and FEATURED_PATH.exists():
        _FEATURED_PETS = json.loads(FEATURED_PATH.read_text())


load_artifacts()


class PetInput(BaseModel):
    Name: str = Field(default="Lucky", max_length=80)
    Type: int = Field(default=1, ge=1, le=2, description="1=Dog, 2=Cat")
    Age: int = Field(default=24, ge=0, le=255, description="Age in months")
    Breed1: int = Field(default=307, ge=0, le=400)
    Breed2: int = Field(default=0, ge=0, le=400)
    Gender: int = Field(default=1, ge=1, le=3)
    Color1: int = Field(default=1, ge=1, le=7)
    Color2: int = Field(default=0, ge=0, le=7)
    Color3: int = Field(default=0, ge=0, le=7)
    MaturitySize: int = Field(default=2, ge=1, le=4)
    FurLength: int = Field(default=1, ge=1, le=3)
    Vaccinated: int = Field(default=2, ge=1, le=3)
    Dewormed: int = Field(default=2, ge=1, le=3)
    Sterilized: int = Field(default=2, ge=1, le=3)
    Health: int = Field(default=1, ge=1, le=3)
    Quantity: int = Field(default=1, ge=1, le=20)
    Fee: int = Field(default=0, ge=0, le=5000)
    State: int = Field(default=41336, ge=41300, le=41500)
    VideoAmt: int = Field(default=0, ge=0, le=20)
    PhotoAmt: int = Field(default=2, ge=0, le=50)
    Description: str = Field(
        default="Friendly rescued adult dog waiting at a regional shelter, needs vaccination and daily meals.",
        max_length=5000,
    )
    rescuer_verified: bool = Field(default=True)


class DonationRequest(BaseModel):
    pet_id: str = Field(..., min_length=1, max_length=64)
    pack_id: str = Field(..., min_length=1, max_length=64)
    amount_myr: int = Field(..., ge=5, le=5000)
    donor_name: str = Field(default="Kind Animal Lover", max_length=80)
    payment_method: str = Field(default="FPX_SANDBOX", max_length=40)
    apply_sponsor_match: bool = Field(default=True)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    load_artifacts()
    return {
        "status": "ok",
        "model_loaded": _MODEL is not None,
        "featured_pets_count": len(_FEATURED_PETS),
        "payment_mode": "SANDBOX_SIMULATED",
        "paid_llm_apis_used": False,
    }


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    load_artifacts()
    return _METRICS


@app.get("/api/featured-pets")
def get_featured_pets(species: int | None = None, tier: str | None = None) -> dict[str, Any]:
    load_artifacts()
    pets = _FEATURED_PETS
    if species in (1, 2):
        pets = [p for p in pets if p["Type"] == species]
    if tier:
        pets = [p for p in pets if p["care_plan"]["urgency_tier"] == tier.upper()]
    return {"count": len(pets), "pets": pets, "ledger_count": len(_DONATION_LEDGER)}


@app.post("/api/analyze-pet")
def analyze_pet(pet: PetInput, request: Request) -> dict[str, Any]:
    load_artifacts()
    if _MODEL is None:
        raise HTTPException(status_code=503, detail="Model artifact not found. Run src/train.py first.")

    client_ip = request.client.host if request.client else "testclient"
    allowed, remaining = _GUARD.check_rate_limit(client_ip)
    if not allowed:
        raise HTTPException(status_code=429, detail="Rate limit exceeded (anti-bot safeguard).")

    t0 = time.perf_counter()
    pet_dict = pet.model_dump()
    df = pd.DataFrame([pet_dict])
    preds = _MODEL.predict_full(df)
    p_long_stay = float(preds["p_long_stay_raw"][0])
    expected_days = float(preds["expected_days"][0])
    speed_probs = [round(float(x), 4) for x in preds["p_speed_probs"][0]]

    care_plan = estimate_care_plan(pet_dict, p_long_stay, expected_days)
    trust = _GUARD.evaluate_listing_trust(pet_dict, rescuer_verified=pet.rescuer_verified)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "pet_name": pet.Name,
        "ml_prediction": {
            "p_long_stay_100d": round(p_long_stay, 4),
            "expected_shelter_days": round(expected_days, 1),
            "adoption_speed_probs": {
                "same_day": speed_probs[0],
                "1_to_7_days": speed_probs[1],
                "8_to_30_days": speed_probs[2],
                "31_to_90_days": speed_probs[3],
                "over_100_days": speed_probs[4],
            },
            "inference_latency_ms": latency_ms,
            "inference_cost_usd": 0.0,
        },
        "care_plan": care_plan,
        "trust_and_safety": trust,
        "rate_limit_remaining": remaining,
    }


@app.post("/api/analyze-photo")
async def analyze_photo_endpoint(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB).")
    try:
        return analyze_pet_photo(data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")


@app.post("/api/donate")
def sandbox_donate(req: DonationRequest) -> dict[str, Any]:
    load_artifacts()
    pet = next((p for p in _FEATURED_PETS if p["PetID"] == req.pet_id), None)
    pet_name = pet["Name"] if pet else f"Rescue #{req.pet_id}"
    sponsor_match_myr = (
        min(req.amount_myr, 100)
        if (req.apply_sponsor_match and (pet is None or pet["care_plan"]["sponsor_match_eligible"]))
        else 0
    )
    total_credit_myr = req.amount_myr + sponsor_match_myr

    if pet is not None:
        pet["raised_myr"] = int(pet.get("raised_myr", 0)) + total_credit_myr

    receipt = {
        "receipt_id": f"PAW-{uuid.uuid4().hex[:8].upper()}",
        "mode": "SANDBOX_SIMULATED_NO_REAL_CHARGE",
        "pet_id": req.pet_id,
        "pet_name": pet_name,
        "pack_id": req.pack_id,
        "donor_name": req.donor_name,
        "donor_paid_myr": req.amount_myr,
        "sponsor_match_myr": sponsor_match_myr,
        "total_credit_myr": total_credit_myr,
        "payout_breakdown_myr": {
            "shelter_or_rescuer_92pct": round(req.amount_myr * 0.92 + sponsor_match_myr, 2),
            "petfinder_sustainability_5pct": round(req.amount_myr * 0.05, 2),
            "payment_gateway_3pct": round(req.amount_myr * 0.03, 2),
        },
        "payment_method": req.payment_method,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _DONATION_LEDGER.append(receipt)
    return receipt


@app.get("/api/economics")
def economics_simulator(
    mau: int = 1000,
    conversion_pct: float = 6.0,
    avg_myr: float = 45.0,
    sponsor_match_pct: float = 25.0,
    hosting_usd: float = 6.0,
) -> dict[str, Any]:
    return compute_unit_economics(
        monthly_active_users=max(100, min(mau, 1_000_000)),
        donor_conversion_rate=max(0.005, min(conversion_pct / 100.0, 0.5)),
        avg_donation_myr=max(5.0, min(avg_myr, 1000.0)),
        sponsor_match_lift=max(0.0, min(sponsor_match_pct / 100.0, 1.0)),
        monthly_hosting_usd=max(0.0, min(hosting_usd, 500.0)),
    )


@app.get("/", response_class=HTMLResponse)
def index_page() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")
