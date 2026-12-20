# PawSponsor AI — PetFinder.my AI Fur Good

Zero-API-cost machine learning digital fundraising engine built for the **Kaggle PetFinder.my – AI Fur Good** Hackathon ($50,000 prize pool).

## What It Does
- **Calibrated Long-Stay Risk ML Engine (`src/model.py`, `src/train.py`):** 5-fold `GroupKFold(RescuerID)` validated ensemble (HistGradientBoosting + TF-IDF/Tabular Logistic Regression + SVD) trained on 14,993 PetFinder.my profiles (ROC-AUC **0.7513**, PR-AUC **0.5392**, ECE **0.0068**, Top-20% Lift **2.06x**, **2.32 MB** artifact, **~30 ms** CPU latency, **$0.00** LLM API cost).
- **Itemized RM Micro-Sponsorship Engine (`src/care_economics.py`):** Translates ML risk & missing medical milestones into concrete RM 20–300 digital care packs with 1:1 corporate brand match eligibility and anti-abuse/spam safeguards.
- **Zero-Cost Local CPU Photo Quality Advisor (`src/photo_advisor.py`):** Evaluates sharpness, brightness, contrast, and framing in <15 ms using Pillow + NumPy.
- **Live Web App & PetFinder.my Embeddable Widget (`src/app.py`):** FastAPI application with real-time ML scoring on fresh inputs, donor discovery gallery, sandbox checkout (`SANDBOX_SIMULATED_NO_REAL_CHARGE`), and interactive unit economics simulator.

## Quickstart
```bash
pip install -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 src/train.py
uvicorn src.app:app --host 0.0.0.0 --port 8000
```

## Tests
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -v
```

## License
- Code: **MIT License** (`LICENSE`)
- Documentation & Writeup: **CC BY 4.0**

## Repository
https://github.com/IronCodeTrade/pawsponsor-ai-petfinder
