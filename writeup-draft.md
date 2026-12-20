# PawSponsor AI: Zero-API-Cost ML Micro-Sponsorship Engine for PetFinder.my

## 1. The Problem: Why "Donate Now" Fails Shelters and Rescuers
PetFinder.my has helped over 230,000 rescue animals across Malaysia, yet a generic "Donate Now" button rarely converts everyday animal lovers into donors. Analysis of **14,993 historical PetFinder.my profiles** reveals why funding is both urgent and unevenly distributed:

- **27.99% of listed pets (4,197 animals)** remain unadopted after 100+ days (`AdoptionSpeed == 4`), creating heavy recurring food and veterinary costs for shelters and solo rescuers.
- **Injured animals face steep delays:** long-stay rates jump from **27.7%** (healthy) to **35.6%** (minor injury) and **41.2%** (serious injury).
- **Severe regional disparity:** while Selangor averages **24.7%** >100-day stays, shelters in Melaka (**58.4%**), Negeri Sembilan (**42.7%**), Pulau Pinang (**35.6%**), and Perak (**33.6%**) face 1.4x–2.4x higher long-stay burdens.

Shelters cannot afford expensive LLM/VLM API wrappers whose monthly bills eat into donations. **PawSponsor AI** solves this with a lightweight, zero-API-cost machine learning engine that runs in **~30 ms on a single CPU core** and turns static pet listings into transparent, itemized Malaysian Ringgit (MYR) micro-sponsorships.

---

## 2. Solution & Money Flow: Who Pays and How Funds Reach Animals
PawSponsor AI works both as a **standalone donor discovery web app** and as a **drop-in embeddable widget** for PetFinder.my pet profile pages (demonstrated strictly on starter/synthetic data; **zero scraping or querying of live PetFinder.my**).

Instead of vague donation requests, our ML model scores each pet's calibrated probability of remaining unadopted >100 days and expected shelter care-days, then generates concrete, low-friction digital **Micro-Sponsorship Packs** tied to the animal's actual status:
- *Deworming & Parasite Care* — **RM 20 (~$4.50)** (impulse entry tier)
- *7-Day Nutritious Meals Pack* — **RM 25–53 (~$5.60–$11.90)** scaled by species, size, and litter count
- *Core Vaccination Shield* — **RM 45 (~$10.13)** when unvaccinated/unknown
- *Subsidized Spay/Neuter Milestone* — **RM 100–150 (~$22.50–$33.75)** for pets >=4 months
- *Vet Checkup / Emergency Injury Fund* — **RM 120–300 (~$27–$67.50)** for injured pets

**Who pays?**
1. **Everyday Animal Lovers (Micro-Sponsors):** People who cannot adopt today can sponsor a specific pet's meal or vaccine pack in two clicks via local rails (FPX / DuitNow / Card) and receive a shareable digital Impact Receipt (100% digital, zero physical merchandise or shipping).
2. **Corporate Pet-Brand Match Pools:** Pet food and veterinary brands fund 1:1 matching pools (capped at RM 100/gift) restricted strictly to ML-identified `HIGH` and `CRITICAL` long-stay pets, earning verified animal-welfare attribution.

**Payout split & simulated hooks:**
- **92%** direct to verified shelter/rescuer account (plus 100% of corporate match).
- **5%** to PetFinder.my platform sustainability fund.
- **3%** payment gateway processing fee.
- **Sandbox Disclosure:** All FPX/Card checkouts, corporate match credits, and payout webhooks in the live demo are **explicitly SANDBOX / SIMULATED** (flagged `SANDBOX_SIMULATED_NO_REAL_CHARGE`) so judges can test checkout safely without real charges.

**Anti-Bot & Fraud Safeguards:**
- Per-IP sliding-window rate limiter on all inference endpoints.
- Automated listing trust guard flagging missing photos, abnormally high adoption fees (>RM 500), duplicate campaign description hashes (copy-paste spam), and off-platform payment phishing tokens (`bit.ly`, `usdt`, `telegram`).
- Tiered payout escrow: verified shelters receive automated weekly settlement; unverified individual rescuers require vet-clinic voucher or proof-of-receipt verification before MYR release.

---

## 3. Data Science & Modeling Validation
All modeling is reproducible end-to-end in the attached public Kaggle Notebook using the official **PetFinder.my Adoption Prediction (14,993 rows, 5,595 unique rescuers)** and **Pawpularity (9,912 rows)** starter datasets.

### Preventing Rescuer Data Leakage
Because individual rescuers post multiple listings with shared styles and shelter environments, naive random splits leak rescuer identity. On our full ensemble, naive 5-fold `StratifiedKFold` inflated ROC-AUC to **0.7929**, whereas honest **5-fold `GroupKFold(groups=RescuerID)`** yielded **0.7513** — catching **+0.0416 leakage inflation**. All reported metrics below use strict `GroupKFold(RescuerID)`, with all frequency encodings, scalers, TF-IDF vectorizers, and SVD components fit strictly inside each training fold.

### 5-Fold GroupKFold Ablation Study (Target: Unadopted >100 Days)
| Model Variant | ROC-AUC | PR-AUC | Brier Score | ECE | Top-20% Lift |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy Prior Baseline | 0.4623 | 0.2638 | 0.2020 | 0.0000 | 0.90x |
| Text-Only (TF-IDF + LogReg) | 0.6263 | 0.3696 | 0.1959 | 0.0297 | 1.43x |
| Tabular-Only (LogReg, 51 features) | 0.7350 | 0.5196 | 0.1723 | 0.0109 | 2.04x |
| Tabular-Only (HistGBM) | 0.7457 | 0.5311 | 0.1698 | 0.0113 | 2.05x |
| **PawSponsor Ensemble (Raw — Selected)** | **0.7513** | **0.5392** | **0.1684** | **0.0068** | **2.06x** |
| PawSponsor Ensemble (Isotonic Calibrated) | 0.7456 | 0.5279 | 0.1694 | 0.0076 | 2.05x |

**Key scientific findings:**
1. **Ensemble synergy & natural calibration:** Blending HistGradientBoosting (51 engineered tabular features + 24-dim SVD text embeddings) with a joint sparse Tabular + 4,000-feature TF-IDF Logistic Regression achieves the highest ROC-AUC (**0.7513**), PR-AUC (**0.5392**), and lowest Expected Calibration Error (**ECE = 0.0068**). We tested nested Isotonic Regression and **rejected it** because it slightly overfit on 14,993 rows.
2. **Actionable fundraising lift:** Prioritizing the top 20% highest-risk pets for Corporate Match Pools captures **41.2%** of all true >100-day pets (**2.06x lift** over random allocation).
3. **Multi-class Expected Care-Days:** A companion 5-class `AdoptionSpeed` HistGBM achieves **QWK = 0.3134** and **Expected Days MAE = 36.68 days**, providing realistic care-window estimates.
4. **Selection-bias insight (Sterilization x Age):** Overall, sterilized pets show higher >100d rates (41.6% vs 21.4%), and the gap persists within every age bucket (e.g., 4–12m: 41.7% vs 33.8%). This reflects shelter selection bias (shelters sterilize animals already waiting longer in care), not sterilization hurting adoption—so our care engine still recommends sterilization packs for unsterilized pets >=4 months.
5. **Honest negative result on Pawpularity metadata (9,912 rows):** 5-fold CV on the 12 binary Pawpularity photo flags yielded **RMSE 20.5906** (Ridge) and **20.6280** (HistGBM) vs **20.5919** mean baseline—negligible predictive power without heavy vision backbones. Rather than bolting on an expensive GPU/VLM API, we document this negative finding and ship a **$0-cost local CPU photo quality advisor** (Pillow + NumPy Laplacian sharpness, brightness, contrast, and center framing) directly targeting `Blur` (the strongest negative correlate, `r = -0.0235`).

### Subgroup Error Analysis
Out-of-fold performance stays consistent across Dogs (AUC **0.7490**) and Cats (**0.7391**), Healthy (**0.7454**) and Injured (**0.7350**), and photo counts (**0.7321–0.7508**). Performance is slightly lower in Regional Malaysia (**0.7182**, n=2,434) than Klang Valley (**0.7479**, n=12,559) due to smaller regional sample sizes, and inside narrow age bands (`4-12m`: **0.6954**) where age variance is removed.

---

## 4. Operating Cost & Fundraising Margin (per 1,000 Active Users)
Because PawSponsor AI uses **zero paid LLM/VLM APIs**, the full exported ensemble is only **2.32 MB** on disk and runs in **30.45 ms** per pet on 1 CPU core.

| Monthly Scenario (1,000 MAU) | Donor Conv. | Avg Gift | Sponsor Match | Total Raised (USD) | Hosting + CPU Inference | Tech % of Raised | Net to Animals (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Conservative | 3% (30 donors) | RM 35 | +10% | $259.88 | **$6.02** ($6 VPS + $0.016 CPU) | 2.32% | $246.77 |
| **Base Case** | **6% (60 donors)** | **RM 45** | **+25%** | **$759.38** | **$6.02** ($6 VPS + $0.016 CPU) | **0.79%** | **$735.13** |
| Optimistic | 10% (100 donors) | RM 60 | +35% | $1,822.50 | **$6.02** ($6 VPS + $0.016 CPU) | 0.33% | $1,775.98 |

At base-case assumptions, technology overhead is **0.79% of funds raised (126.2x fundraising ROI)**—more than **14x cheaper** than a typical ~$85/month LLM+VLM API wrapper.

---

## 5. Limitations & Open-Source Release
- **Historical distribution shift:** Starter data reflects past PetFinder.my listings; production deployment should recalibrate thresholds quarterly on live PetFinder.my adoption outcomes.
- **No deep visual embeddings:** Avoiding GPU/VLM inference keeps costs near zero, trading away marginal visual-appeal signal in exchange for shelter affordability.
- **Simulated financial rails:** Production rollout requires connecting Malaysia FPX/DuitNow or Stripe Connect KYC onboarding for verified shelters.

All code is released under the **MIT License** and documentation under **CC BY 4.0**, ready for PetFinder.my and rescue organizations worldwide.


- **Zero competition data redistribution:** The public GitHub repository ships 12 explicitly labeled synthetic demo profiles (`SYNTH-001`–`SYNTH-012`, `is_synthetic_demo: true`) scored by the exported model—no raw Kaggle competition rows or descriptions are redistributed.

**Source code (MIT):** https://github.com/IronCodeTrade/pawsponsor-ai-petfinder  
**Public Kaggle Notebook (CPU, Offline Reproducible):** https://www.kaggle.com/code/krzysztofmichalakbiz/pawsponsor-ai-petfinder-my-ai-fur-good
