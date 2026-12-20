"""Itemized Micro-Sponsorship Estimator, Anti-Abuse Guard, and Unit Economics Engine.

All Malaysian Ringgit (MYR / RM) care-cost benchmarks are transparent, conservative
shelter-level estimates aligned with Malaysian NGO vet/feeding rates (e.g., SPCA/rescuer
subsidized rates), and all payment/sponsor hooks are clearly flagged as sandboxed.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, asdict
from typing import Any

# Expected midpoint care-days for each PetFinder AdoptionSpeed class
# Class 0: Same day (0.5d), Class 1: 1-7d (4d), Class 2: 8-30d (19d),
# Class 3: 31-90d (60d), Class 4: >100d unadopted (conservative 120d cap for budgeting)
CLASS_EXPECTED_DAYS = [0.5, 4.0, 19.0, 60.0, 120.0]

MYR_TO_USD = 0.225  # ~4.44 MYR per USD reference rate

# Daily food & litter/consumable cost in MYR by (species, maturity_size)
# Type 1 = Dog, Type 2 = Cat; MaturitySize 1=Small, 2=Medium, 3=Large, 4=Extra Large
DAILY_FOOD_MYR = {
    (1, 1): 4.0,
    (1, 2): 5.5,
    (1, 3): 7.5,
    (1, 4): 9.5,
    (2, 1): 3.5,
    (2, 2): 4.0,
    (2, 3): 4.5,
    (2, 4): 5.0,
}


@dataclass
class SponsorshipPack:
    pack_id: str
    title: str
    category: str
    amount_myr: int
    amount_usd: float
    rationale: str
    priority: str  # "critical" | "high" | "standard"


def estimate_care_plan(
    pet: dict[str, Any],
    p_long_stay: float,
    expected_days: float,
) -> dict[str, Any]:
    """Translates ML risk predictions + pet medical status into itemized RM micro-sponsorship packs."""
    species = int(pet.get("Type", 1))
    maturity = int(pet.get("MaturitySize", 2))
    qty = max(1, min(int(pet.get("Quantity", 1)), 10))
    age = max(0, int(pet.get("Age", 12)))
    vaccinated = int(pet.get("Vaccinated", 3))
    dewormed = int(pet.get("Dewormed", 3))
    sterilized = int(pet.get("Sterilized", 3))
    health = int(pet.get("Health", 1))

    daily_food = DAILY_FOOD_MYR.get((species, maturity), 5.0) * qty
    # Plan funding window: cap single campaign horizon at 30 days of food so goals stay achievable
    horizon_days = int(round(min(max(expected_days, 7.0), 30.0)))
    food_30d_myr = int(round(daily_food * horizon_days))
    food_7d_myr = max(15, int(round(daily_food * 7)))

    packs: list[SponsorshipPack] = []

    # 1. Medical / Injury triage (Critical)
    if health == 3:
        packs.append(SponsorshipPack(
            pack_id="vet_critical",
            title="Emergency Vet Treatment & Recovery Fund",
            category="medical",
            amount_myr=300 * min(qty, 2),
            amount_usd=round(300 * min(qty, 2) * MYR_TO_USD, 2),
            rationale="Pet listed with Serious Injury (Health=3); 41.2% historical >100d stay rate without urgent care.",
            priority="critical",
        ))
    elif health == 2:
        packs.append(SponsorshipPack(
            pack_id="vet_minor",
            title="Vet Checkup & Injury Care Pack",
            category="medical",
            amount_myr=120 * min(qty, 2),
            amount_usd=round(120 * min(qty, 2) * MYR_TO_USD, 2),
            rationale="Pet listed with Minor Injury (Health=2); 35.6% historical >100d stay rate.",
            priority="critical",
        ))

    # 2. Vaccination
    if vaccinated in (2, 3):
        amt = 45 * min(qty, 3)
        packs.append(SponsorshipPack(
            pack_id="vaccine",
            title="Core Vaccination Shield",
            category="preventive",
            amount_myr=amt,
            amount_usd=round(amt * MYR_TO_USD, 2),
            rationale="Unvaccinated or status unknown; boosts shelter safety and adopter confidence.",
            priority="high",
        ))

    # 3. Deworming
    if dewormed in (2, 3):
        amt = 20 * min(qty, 3)
        packs.append(SponsorshipPack(
            pack_id="deworm",
            title="Deworming & Parasite Care",
            category="preventive",
            amount_myr=amt,
            amount_usd=round(amt * MYR_TO_USD, 2),
            rationale="Low-ticket RM 20 impulse pack ideal for first-time micro-sponsors.",
            priority="standard",
        ))

    # 4. Spay / Neuter (only for pets >= 4 months)
    if sterilized in (2, 3) and age >= 4:
        base_spay = 150 if species == 1 else 100
        amt = base_spay * min(qty, 2)
        packs.append(SponsorshipPack(
            pack_id="sterilize",
            title="Subsidized Spay / Neuter Milestone",
            category="preventive",
            amount_myr=amt,
            amount_usd=round(amt * MYR_TO_USD, 2),
            rationale="NGO-subsidized sterilization prevents future stray overpopulation.",
            priority="high",
        ))

    # 5. Weekly food micro-pack (always available as easy RM 15-45 entry point)
    packs.append(SponsorshipPack(
        pack_id="food_7d",
        title="7-Day Nutritious Meals Pack",
        category="food",
        amount_myr=food_7d_myr,
        amount_usd=round(food_7d_myr * MYR_TO_USD, 2),
        rationale=f"Covers 7 days of daily feeding (~RM {daily_food:.1f}/day for {qty} {'dog' if species == 1 else 'cat'}{'s' if qty > 1 else ''}).",
        priority="standard",
    ))

    # 6. Monthly care booster for high long-stay risk pets
    if p_long_stay >= 0.35:
        packs.append(SponsorshipPack(
            pack_id="food_horizon",
            title=f"{horizon_days}-Day Long-Stay Care Guardian",
            category="food",
            amount_myr=food_30d_myr,
            amount_usd=round(food_30d_myr * MYR_TO_USD, 2),
            rationale=f"ML model estimates {p_long_stay*100:.1f}% risk of >100-day stay (~{expected_days:.0f} expected days).",
            priority="high",
        ))

    total_goal_myr = sum(p.amount_myr for p in packs)
    # Urgency score (0-100): blends calibrated ML long-stay risk (65%), health severity (25%), missing care (10%)
    health_boost = {1: 0.0, 2: 0.65, 3: 1.0}.get(health, 0.0)
    missing_care_ratio = (
        int(vaccinated != 1) + int(dewormed != 1) + int(sterilized != 1 and age >= 4)
    ) / 3.0
    urgency_score = round(
        min(100.0, 100.0 * (0.65 * p_long_stay + 0.25 * health_boost + 0.10 * missing_care_ratio)),
        1,
    )
    if urgency_score >= 55:
        tier = "CRITICAL"
    elif urgency_score >= 35:
        tier = "HIGH"
    elif urgency_score >= 20:
        tier = "MODERATE"
    else:
        tier = "STANDARD"

    # Corporate brand match eligibility (pet food brands match 1:1 up to RM 100 on CRITICAL/HIGH long-stay pets)
    sponsor_match_eligible = tier in ("CRITICAL", "HIGH")

    return {
        "urgency_score": urgency_score,
        "urgency_tier": tier,
        "p_long_stay_100d": round(float(p_long_stay), 4),
        "expected_shelter_days": round(float(expected_days), 1),
        "daily_food_myr": round(daily_food, 2),
        "recommended_goal_myr": total_goal_myr,
        "recommended_goal_usd": round(total_goal_myr * MYR_TO_USD, 2),
        "sponsor_match_eligible": sponsor_match_eligible,
        "packs": [asdict(p) for p in packs],
        "payout_split": {
            "shelter_or_rescuer_pct": 92.0,
            "petfinder_platform_sustainability_pct": 5.0,
            "payment_gateway_fee_pct": 3.0,
            "mode": "SANDBOX_SIMULATED",
        },
    }


class AntiAbuseGuard:
    """Lightweight bot, spam, and campaign-fraud safeguard with zero external API cost."""

    def __init__(self, max_requests_per_min: int = 30) -> None:
        self.max_requests_per_min = max_requests_per_min
        self._request_log: dict[str, list[float]] = {}
        self._seen_desc_hashes: set[str] = set()

    def check_rate_limit(self, client_key: str) -> tuple[bool, int]:
        now = time.time()
        window = [t for t in self._request_log.get(client_key, []) if now - t < 60.0]
        if len(window) >= self.max_requests_per_min:
            self._request_log[client_key] = window
            return False, 0
        window.append(now)
        self._request_log[client_key] = window
        return True, self.max_requests_per_min - len(window)

    def evaluate_listing_trust(self, pet: dict[str, Any], rescuer_verified: bool = False) -> dict[str, Any]:
        flags: list[str] = []
        risk = 0.0

        desc = str(pet.get("Description") or "").strip()
        fee = float(pet.get("Fee") or 0)
        photos = int(pet.get("PhotoAmt") or 0)
        qty = int(pet.get("Quantity") or 1)

        if len(desc) < 20:
            flags.append("Very short description (<20 chars) — require rescuer details before fundraising payout.")
            risk += 0.25
        if photos == 0:
            flags.append("No pet photo attached — blocked from featured fundraising feed until photo uploaded.")
            risk += 0.35
        if fee > 500:
            flags.append(f"Unusually high adoption fee (RM {fee:.0f}) — flagged for manual shelter review.")
            risk += 0.25
        if qty > 8:
            flags.append(f"Large group listing ({qty} animals) — cap automated micro-sponsorship goal until verified.")
            risk += 0.15

        # Duplicate description spam detection
        if len(desc) >= 40:
            norm = " ".join(desc.lower().split())
            h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
            if h in self._seen_desc_hashes:
                flags.append("Duplicate campaign description hash detected — potential copy-paste spam.")
                risk += 0.30
            else:
                self._seen_desc_hashes.add(h)

        # External payment link phishing heuristic
        lower_d = desc.lower()
        if any(tok in lower_d for tok in ["bit.ly", "tinyurl", "t.me/", "telegram", "crypto", "usdt", "whatsapp me money"]):
            flags.append("Suspicious off-platform payment/shortlink pattern detected — auto-hold payout.")
            risk += 0.50

        risk = round(min(1.0, risk), 2)
        if not rescuer_verified:
            payout_policy = "Escrow hold: direct vet-clinic voucher or proof-of-receipt required before RM release."
        else:
            payout_policy = "Verified Shelter Tier: automated weekly FPX/DuitNow settlement (92% net)."

        status = "BLOCKED_REVIEW" if risk >= 0.6 else ("HOLD_VERIFY" if risk >= 0.3 else "PASS")
        return {
            "trust_status": status,
            "abuse_risk_score": risk,
            "flags": flags,
            "payout_policy": payout_policy,
        }


def compute_unit_economics(
    monthly_active_users: int = 1000,
    donor_conversion_rate: float = 0.06,
    avg_donation_myr: float = 45.0,
    sponsor_match_lift: float = 0.25,
    monthly_hosting_usd: float = 6.0,
    inference_cost_per_1k_req_usd: float = 0.002,
    requests_per_user: int = 8,
) -> dict[str, Any]:
    """Transparent unit economics calculator per 1,000 MAU (or custom scale)."""
    donors = monthly_active_users * donor_conversion_rate
    gross_donor_myr = donors * avg_donation_myr
    sponsor_match_myr = gross_donor_myr * sponsor_match_lift
    total_raised_myr = gross_donor_myr + sponsor_match_myr
    total_raised_usd = total_raised_myr * MYR_TO_USD

    total_requests = monthly_active_users * requests_per_user
    inference_usd = (total_requests / 1000.0) * inference_cost_per_1k_req_usd
    total_tech_cost_usd = monthly_hosting_usd + inference_usd

    gateway_fee_usd = (gross_donor_myr * 0.03) * MYR_TO_USD
    net_to_animals_usd = total_raised_usd - gateway_fee_usd - total_tech_cost_usd
    tech_cost_ratio_pct = (total_tech_cost_usd / max(total_raised_usd, 0.01)) * 100.0
    roi_multiple = total_raised_usd / max(total_tech_cost_usd, 0.01)

    return {
        "monthly_active_users": monthly_active_users,
        "estimated_monthly_donors": round(donors, 1),
        "gross_donor_myr": round(gross_donor_myr, 2),
        "sponsor_match_myr": round(sponsor_match_myr, 2),
        "total_raised_myr": round(total_raised_myr, 2),
        "total_raised_usd": round(total_raised_usd, 2),
        "monthly_hosting_usd": round(monthly_hosting_usd, 2),
        "monthly_inference_usd": round(inference_usd, 4),
        "total_tech_cost_usd": round(total_tech_cost_usd, 2),
        "gateway_fee_usd": round(gateway_fee_usd, 2),
        "net_to_animals_usd": round(net_to_animals_usd, 2),
        "tech_cost_pct_of_raised": round(tech_cost_ratio_pct, 3),
        "fundraising_roi_multiple": round(roi_multiple, 1),
    }
