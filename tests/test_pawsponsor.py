"""End-to-end automated verification suite for PawSponsor AI."""
from __future__ import annotations

import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.app import app

client = TestClient(app)


def test_health_and_metrics():
    r = client.get("/api/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert d["model_loaded"] is True
    assert d["paid_llm_apis_used"] is False

    m = client.get("/api/metrics")
    assert m.status_code == 200
    md = m.json()
    assert md["dataset"]["adoption_rows"] == 14993
    assert md["dataset"]["pawpularity_rows"] == 9912


def test_fresh_pet_ml_inference_and_edge_cases():
    r1 = client.post("/api/analyze-pet", json={
        "Name": "Shadow",
        "Type": 1,
        "Age": 48,
        "Health": 3,
        "Vaccinated": 2,
        "Dewormed": 2,
        "Sterilized": 2,
        "State": 41332,
        "PhotoAmt": 2,
        "Description": "Senior injured stray dog rescued in Melaka, urgently needs vet surgery and meals.",
        "rescuer_verified": True,
    })
    assert r1.status_code == 200
    d1 = r1.json()
    assert 0.0 <= d1["ml_prediction"]["p_long_stay_100d"] <= 1.0
    assert d1["care_plan"]["urgency_tier"] in ("CRITICAL", "HIGH")
    assert any(p["pack_id"] == "vet_critical" for p in d1["care_plan"]["packs"])
    assert d1["trust_and_safety"]["trust_status"] == "PASS"

    r2 = client.post("/api/analyze-pet", json={
        "Name": "",
        "Type": 2,
        "Age": 2,
        "Health": 1,
        "PhotoAmt": 0,
        "Fee": 900,
        "Description": "Send crypto usdt to bit.ly/scam",
        "rescuer_verified": False,
    })
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["trust_and_safety"]["trust_status"] == "BLOCKED_REVIEW"
    assert len(d2["trust_and_safety"]["flags"]) >= 3


def test_local_cpu_photo_advisor():
    buf = io.BytesIO()
    img = Image.new("RGB", (640, 480), color=(140, 120, 100))
    img.save(buf, format="JPEG")
    buf.seek(0)
    r = client.post("/api/analyze-photo", files={"file": ("pet.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert d["width"] == 640 and d["height"] == 480
    assert 10 <= d["quality_score"] <= 100
    assert d["inference_engine"] == "local_cpu_pillow_numpy_zero_api_cost"


def test_featured_gallery_and_sandbox_checkout():
    g = client.get("/api/featured-pets")
    assert g.status_code == 200
    pets = g.json()["pets"]
    assert len(pets) == 12
    for p in pets:
        assert p.get("is_synthetic_demo") is True
        assert str(p.get("PetID", "")).startswith("SYNTH-")

    first = pets[0]
    pack = first["care_plan"]["packs"][0]
    before = first["raised_myr"]
    d = client.post("/api/donate", json={
        "pet_id": first["PetID"],
        "pack_id": pack["pack_id"],
        "amount_myr": pack["amount_myr"],
        "donor_name": "Pytest Donor",
        "apply_sponsor_match": True,
    })
    assert d.status_code == 200
    res = d.json()
    assert res["mode"] == "SANDBOX_SIMULATED_NO_REAL_CHARGE"
    assert res["total_credit_myr"] >= pack["amount_myr"]

    g2 = client.get("/api/featured-pets").json()["pets"]
    updated = next(p for p in g2 if p["PetID"] == first["PetID"])
    assert updated["raised_myr"] == before + res["total_credit_myr"]


def test_economics_and_homepage():
    e = client.get("/api/economics?mau=1000&conversion_pct=6&avg_myr=45&sponsor_match_pct=25&hosting_usd=6")
    assert e.status_code == 200
    ed = e.json()
    assert ed["tech_cost_pct_of_raised"] < 1.0
    assert ed["fundraising_roi_multiple"] > 100.0

    home = client.get("/")
    assert home.status_code == 200
    assert "PawSponsor AI" in home.text
