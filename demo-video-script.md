# PawSponsor AI — 3-Minute Demo Video Script (Target: 2:45)

> **Judging Tip from Rubric:** Reviewers first screen all eligible entries on their demo videos (<= 3 minutes) to shortlist the Top 100. Flashy editing earns zero extra points — clarity, working live system on fresh inputs, and honest numbers win.

### [0:00 – 0:25] The Problem & Real Data Hook
- **Screen:** Show `figures/01_eda_long_stay_drivers.png`.
- **Voiceover:** "On PetFinder.my, 28% of rescue animals wait over 100 days for adoption—and injured pets or regional shelters in Melaka and Penang face 35% to 58% long-stay rates. A generic 'Donate Now' button rarely sparks action, and shelters can't afford expensive LLM APIs. We built **PawSponsor AI**: a zero-API-cost machine learning micro-sponsorship engine that runs in 30 milliseconds on a single CPU."

### [0:25 – 1:15] Live System Demo on Fresh Inputs (Tab 1)
- **Screen:** Open PawSponsor AI web app -> **Tab 1: Live Pet ML Analyzer**.
- **Action:** Type a brand-new pet (e.g., *Biscuit*, 36-month Dog, Minor Injury, Pulau Pinang, Unvaccinated, fresh rescue story). Click **Run Live ML Care-Plan Analysis**.
- **Voiceover:** "Our trained scikit-learn ensemble scores Biscuit live in under 35 milliseconds at $0 API cost, predicting long-stay risk and expected shelter days. Instead of a vague donation box, it generates itemized Ringgit micro-sponsorship packs: RM 120 Vet Checkup, RM 45 Vaccination, RM 20 Deworming, and 7-day meals—plus an automated anti-abuse trust check."
- **Action:** Upload a sample pet photo -> click **Analyze Photo Sharpness & Framing** to show the $0-cost local CPU photo quality grader.

### [1:15 – 1:55] Donor Discovery, Embeddable Widget & Sandbox Checkout (Tabs 2 & 3)
- **Screen:** Switch to **Tab 2: Donor Discovery**. Filter by `CRITICAL` urgency. Click **Sandbox Sponsor** on a real PetFinder starter pet. Show the live progress bar update and the **Sandbox Receipt** (92% shelter / 5% PetFinder / 3% gateway + 1:1 Corporate Brand Match).
- **Screen:** Switch to **Tab 3: PetFinder.my Embeddable Widget** to show how it drops into a pet listing page with zero scraping of live PetFinder.my.

### [1:55 – 2:30] Validation Rigor & Unit Economics (Notebook + Tab 4)
- **Screen:** Briefly show `figures/02_model_validation_ablation.png`, `03_calibration_and_lift.png`, and `04_error_analysis_and_pawpularity.png`.
- **Voiceover:** "In our public Kaggle Notebook, we caught +0.0416 rescuer leakage using GroupKFold by RescuerID, reached 0.7513 ROC-AUC with 0.0068 calibration error and 2.06x top-20% targeting lift, and honestly documented why Pawpularity metadata alone doesn't justify costly GPU/VLM APIs."
- **Screen:** Switch to **Tab 4: Unit Economics**.
- **Voiceover:** "Per 1,000 monthly active users, hosting plus CPU inference costs just $6.02 a month against $759 raised in our base case—under 0.8% tech overhead, leaving over 99% margin for the animals."

### [2:30 – 2:45] Closing
- **Screen:** Title card with GitHub repo + MIT License + Kaggle Notebook link.
- **Voiceover:** "PawSponsor AI is open-source under MIT, tested end-to-end, and ready for PetFinder.my and shelters worldwide. Thank you."
