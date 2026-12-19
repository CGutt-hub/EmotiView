# EmotiView: Neural-Autonomic Synchrony in Conscious Emotional Processing

**Author:** Cagatay Özcan Jagiello Gutt ([ORCID 0000-0002-1774-532X](https://orcid.org/0000-0002-1774-532X))

> **Status: Paper in preparation.** This repository is the public frontpage of a master's thesis that is close to submission ("Masterarbeit kurz vor Abgabe", as of December 2026). No peer-reviewed article exists yet; results below are preliminary/thesis results and may change in the manuscript. The manuscript placeholder lives in [`paper/`](paper/).

| Platform | Role | Contents |
|----------|------|----------|
| [OSF](https://osf.io/gwfyn/overview) | Research output | Project description (abstract), documentation/wiki |
| [GitHub](https://github.com/CGutt-hub/EmotiView) | Technical implementation | Analysis pipeline, aggregated results, proposal |
| [`EV_proposal.pdf`](EV_proposal.pdf) | Proposal | Original research proposal (methodology & analysis plan) |
| [`abstract.md`](abstract.md) | Abstract | Thesis abstract (synced from the private source repository) |

## Abstract

Emotional states are fundamentally embodied, emerging from the dynamic interplay between central neural processing and peripheral physiological adjustments orchestrated by the autonomic nervous system (ANS). Understanding how brain activity and these peripheral signals co-vary across emotional conditions is crucial for elucidating brain-body interactions. This thesis reports two studies. The first (EV1, *N* = 5) is a pilot investigation validating a fully automated, modular Nextflow analysis pipeline — the AnalysisToolbox (ATBX) — using simultaneously recorded EEG, ECG, EDA, and fNIRS during emotion induction with validated video clips. The second study (EV2, *N* = 32) applies this infrastructure to the publicly available DEAP dataset to test four pre-registered hypotheses about emotional modulation of multimodal physiology at the group level.

EV2 analyses employed Linear Mixed Models (LMMs) with condition bin as fixed effect and participant random intercept, separating within-person condition effects from stable between-participant baseline differences. Group-level results confirmed that emotional conditions reliably modulate EEG spectral power across frontal and parietal regions (WP1): frontal beta showed robust arousal-dependent desynchronisation across all lower-arousal conditions relative to the high-arousal reference (all *p* < .001), while frontal theta was selectively elevated for positive-valence content (β = +73.19, *p* < .001), consistent with reward-related and approach-motivational engagement of anterior cortical networks. Frontal alpha asymmetry (FAI) showed a significant but small group-level effect (χ² = 12.40, *p* = .030) dominated by stable between-participant variance (ICC = .958), indicating that trait-level hemispheric bias strongly constrains state-dependent modulation. EDA and pulse-rate variability LMMs produced degenerate model fits, precluding effect-size interpretation from these streams without reprocessing using validated peak detection and phasic/tonic decomposition.

Cross-modal correlation data provided tentative evidence for neural-cardiac co-variation at the trial level (*r* = 0.449 for BVP–EEG alpha; WP2), though full group-level inference remains a target for the next pipeline cycle (WP3). A contextual LMM testing whether FAI predicts autonomic condition differentiation yielded a marginal, counter-directional within-person slope (β̂_within = −866, *p* = .059; WP4), inconsistent with the directional prediction of motivational direction theory and attributable in part to a scaling artefact requiring standardisation before reinterpretation.

These results establish a partially confirmed picture of emotional brain-body coordination: EEG spectral responses dissociate along arousal and valence dimensions, with frontal beta indexing arousal level and frontal theta selectively marking positive valence. The ATBX delivers the methodological infrastructure — modular, Parquet-based, Nextflow-orchestrated, with integrated LMM and contextual-LMM modules — needed to address the remaining hypotheses in a purpose-built sample with validated autonomic preprocessing.

## Studies & methods overview

### EV1 — Pilot study (own data, *N* = 5)
Simultaneous recording of **EEG** (prefrontal neural dynamics), **ECG** (heart-rate variability, e.g. RMSSD), **EDA** (sympathetic activity) and **fNIRS** (prefrontal/parietal haemodynamics, informing EEG channel selection) while participants viewed validated emotional video clips (positive / negative / neutral; E-MOVIE database). Subjective measures: Self-Assessment Manikin (SAM), PANAS, BIS/BAS. EV1 primarily validates the end-to-end pipeline; with *N* = 5 it is not powered for group-level inference.

### EV2 — DEAP re-analysis (public data, *N* = 32)
The same pipeline applied to the publicly available [DEAP dataset](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/) (EEG + peripheral physiology during music-video emotion induction, with valence/arousal ratings). EV2 tests the pre-registered hypotheses at group level with LMMs (condition bin as fixed effect, participant random intercept).

## Hypotheses

1. **Emotional modulation of synchrony/physiology:** Neural-autonomic coupling (e.g. Phase Locking Value, PLV, between frontal EEG and HRV/EDA-derived signals) and EEG spectral power are modulated by emotional content (positive/negative vs. neutral; arousal/valence dimensions).
2. **Synchrony and subjective arousal:** The magnitude of neural-autonomic co-variation correlates with subjective arousal ratings.
3. **Baseline vagal tone:** Individual differences in resting-state RMSSD are associated with task-related EEG–HRV synchrony during negative emotional stimuli.
4. **Frontal asymmetry, branch-specific:** Prefrontal asymmetry (FAI) is differentially associated with synchrony involving distinct autonomic branches (EEG–HRV vs. EEG–EDA).

## Data

| Dataset | Source | Availability |
|---------|--------|--------------|
| EV1 pilot recordings | Own data collection, *N* = 5 | **Not public.** Participant-level data are not published here; aggregated results only. Access on request / via OSF after anonymisation and consent check by the PI. |
| EV2 / DEAP | [DEAP dataset](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/) (Koelstra et al.) | Public dataset — please obtain it from the original source under its own terms; it is linked, not copied, here. |
| Aggregated results | This repository, `EV_results/` | Group-level texts/tables only (no participant-level files). |

> ⚠️ **Data-protection note:** Earlier automatic syncs of this repository included participant-level result files (Parquet). Those are being removed from the publishing pipeline (a privacy gate now blocks participant-level directories and `*.parquet` from being staged); removal of the already-published copies is pending a decision by the PI. Do not redistribute participant-level files from older snapshots.

## Interim results (structure)

- **WP1 — EEG spectral modulation:** frontal beta arousal-dependent desynchronisation; frontal theta elevated for positive valence; FAI small group effect, trait-dominated (ICC = .958). *(See abstract.)*
- **WP2 — Cross-modal co-variation:** tentative trial-level BVP–EEG alpha correlation (*r* = 0.449).
- **WP3 — Full group-level synchrony inference:** target for the next pipeline cycle.
- **WP4 — FAI → autonomic differentiation:** marginal, counter-directional; scaling artefact to be resolved before reinterpretation.
- **Open:** EDA / pulse-rate variability streams need reprocessing (validated peak detection, phasic/tonic decomposition) before interpretation.

Aggregated result documents, where published, live in `EV_results/`. Numbers above are thesis-stage and not yet peer-reviewed.

## Reproducibility

The analysis pipeline in `EV_analysis/` is built on the [AnalysisToolbox](https://github.com/CGutt-hub/AnalysisToolbox) — a modular **Nextflow** framework for scalable, reproducible multimodal processing (EEG, fNIRS, ECG, EDA, questionnaires; Parquet-based intermediates; LMM modules). Configuration: `EV_analysis/EV_parameters.config` (where present). DEAP must be obtained from its original source (see Data); EV1 raw data are not public (see Data), so EV1 is reproducible in structure, not from public raw data.

## Repository contents

- `paper/` — manuscript placeholder ("Manuscript in preparation") and planned structure.
- `EV_analysis/` — EmotiView-specific Nextflow pipeline code.
- `EV_results/` — aggregated result documents only (no participant-level data).
- `EV_proposal.pdf` — original research proposal.
- `abstract.md` — thesis abstract.
- `CITATION.cff` — citation metadata.

This repository is a **deploy target**: it is synced from a private source repository by an automated workflow (README, abstract, proposal, pipeline code, aggregated results). Please do not commit participant-level data here.

## Citation

Please cite via [`CITATION.cff`](CITATION.cff) (GitHub: "Cite this repository"). Until the paper appears, cite as: Gutt, C. Ö. J. (2026). *EmotiView: Neural-Autonomic Synchrony in Conscious Emotional Processing* [Master's thesis / paper in preparation]. OSF: https://osf.io/gwfyn/overview

## Licence

**Open / not yet decided.** No licence has been chosen for this repository yet, so default copyright applies and no reuse rights are granted until the author adds a licence. (The DEAP dataset remains under its own terms.)

## Contributors

| Name | Role |
|------|------|
| **Cagatay Özcan Jagiello Gutt** | Principal Investigator / author |
| Ben Gopin | Technical Assistant |
| Gerrit Jostler | Technical Assistant |
