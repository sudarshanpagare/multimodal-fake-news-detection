# Multi-Modal Fake News Detection Using Vision-Language Models with a Multi-Agent System

## 🎓 M.Tech Dissertation Project
- **Candidate:** Sudarshan Madhukar Pagare
- **Research Guide:** Dr. Pravin Game
- **Department:** Department of Computer Engineering
- **Institution:** Pimpri Chinchwad College of Engineering (PCCOE), Pune

---

## 🌟 Executive Project Overview
This project delivers a research-grade **Multi-Modal Fake News Detection System** combining state-of-the-art **Vision-Language Models (VLMs)** with a **Multi-Agent Blackboard Architecture**.

The system analyzes multimodal news content across:
1. **Linguistic & Stylistic Analysis:** Sequence truthfulness, sentiment polarity, and clickbait density.
2. **Vision-Language Cross-Modal Alignment:** BLIP (Salesforce) caption generation and CLIP (OpenAI ViT-B/32) text-image semantic cosine similarity to detect out-of-context images.
3. **Image Forensics & Error Level Analysis (ELA):** Compression discrepancy mapping and localized noise variance analysis to detect digital splicing and tampering.
4. **Metadata & Provenance:** EXIF extraction (camera, date, editing software) with privacy-preserving GPS redaction.
5. **Indic / Hindi Language Support:** Devanagari script detection, regional sensationalism markers, and bidirectional neural translation.
6. **Multi-Source Fact Verification:** TF-IDF semantic claim matching against verified historical fact databases.
7. **Explainable AI (XAI) Consensus Decision:** Dynamic attribution weights, conflicting signal identification, and automated diagnostic Markdown reporting.

---

## 🧬 Collaborative 9-Agent Blackboard Architecture

The system executes an asynchronous blackboard pattern with per-request state isolation:

```
                  ┌──────────────────────────────────────────────┐
                  │          USER MULTI-MODAL SUBMISSION         │
                  │   [News Headline, Article Text, Image File]  │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │       PHASE 1: LANGUAGE & INGESTION          │
                  │      Language Agent (Devanagari / Trans)     │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │         BLACKBOARD (SHARED STATE DICT)       │
                  └──────────────────────┬───────────────────────┘
                                         │
     ┌─────────────────┬─────────────────┼─────────────────┬─────────────────┐
     ▼                 ▼                 ▼                 ▼                 ▼
┌───────────┐    ┌───────────┐    ┌───────────┐    ┌───────────┐    ┌───────────┐
│   TEXT    │    │   IMAGE   │    │ METADATA  │    │  EMOTION  │    │  FORGERY  │
│  ANALYSIS │    │ ALIGNMENT │    │   AGENT   │    │   AGENT   │    │ (ELA MAP) │
│ (RoBERTa) │    │(BLIP/CLIP)│    │  (EXIF)   │    │ (LEXICON) │    │(Tampering)│
└─────┬─────┘    └─────┬─────┘    └─────┬─────┘    └─────┬─────┘    └─────┬─────┘
      │                │                │                │                │
      └────────────────┴────────────────┼────────────────┴────────────────┘
                                        │
                                        ▼
                         ┌─────────────────────────────┐
                         │      FACT CHECK AGENT       │
                         │(TF-IDF Ground-Truth Matches)│
                         └──────────────┬──────────────┘
                                        │
                                        ▼
                         ┌─────────────────────────────┐
                         │   FINAL DECISION (JUDGE)    │
                         │ • Calibrated Verdict        │
                         │ • Dynamic XAI Weights       │
                         │ • REAL / FAKE / UNCERTAIN   │
                         └──────────────┬──────────────┘
                                        │
                                        ▼
                         ┌─────────────────────────────┐
                         │   REPORT GENERATION AGENT   │
                         │ • XAI Markdown Diagnostic   │
                         │ • SQLite Database WAL Store │
                         └─────────────────────────────┘
```

### Micro-Agent Specifications:
1. **Language Agent (`language_agent.py` v2.0):** Devanagari Unicode density detection, Indic sensationalism markers, and translation to English for cross-modal models.
2. **Text Analysis Agent (`text_agent.py` v2.0):** Sequence truthfulness classification, clickbait scoring, uppercase ratios, and DistilBERT sentiment polarity.
3. **Image Analysis Agent (`image_agent.py` v2.0):** Salesforce BLIP captioning and OpenAI CLIP ViT cosine similarity scoring with mismatch thresholding.
4. **Metadata Agent (`metadata_agent.py` v2.0):** EXIF tag parsing via Pillow, camera hardware identification, date validation, and GPS redaction.
5. **Emotion Agent (`emotion_agent.py` v2.0):** Emotion lexicon intensity scoring across fear, anger, urgency, and sensationalism.
6. **Image Forgery Agent (`forgery_agent.py` v2.0):** Error Level Analysis (ELA) and localized 4x4 spatial grid noise variance scanning.
7. **Fact Check Agent (`fact_agent.py` v2.0):** Semantic TF-IDF claim matching against verified historical institutional records.
8. **Final Decision Agent (`decision_agent.py` v2.0 - Judge):** Cross-modal consensus fusion, conflicting signal detection, and dynamic XAI attribution weighting.
9. **Report Generation Agent (`report_agent.py` v2.0):** Diagnostic reporting, executive summaries, and multi-table SQLite logging.

---

## 🛠️ Step-by-Step Installation & Execution Guide

### Prerequisites
- Python 3.10+
- Node.js 18+ (tested with v24.16.0)
- Windows PowerShell

### Option A: 1-Click Launch (Recommended for Windows)
```powershell
# Double-click or execute run_all.ps1 in PowerShell
.\run_all.ps1
```
This spawns:
- **Backend API Server:** `http://127.0.0.1:8000`
- **Frontend Research Suite:** `http://localhost:5173`

---

### Option B: Manual Step-by-Step Launch

#### 1. Setup Python Environment
```powershell
# Activate existing virtual environment
.\venv\Scripts\activate

# Install required dependencies
pip install -r requirements.txt
```

#### 2. Dataset Pipeline (LIAR Benchmark)
```powershell
# Download verified LIAR TSV splits and seed placeholder images (zero synthetic records)
python datasets/download_dataset.py
```
This generates `dataset_index.json` manifest (`schema_version: 3.0.0`) with real counts:
- **Train:** 10,240 statements (5,752 REAL, 4,488 FAKE)
- **Validation:** 1,284 statements (668 REAL, 616 FAKE)
- **Test:** 1,267 statements (714 REAL, 553 FAKE)
- **Total:** 12,791 statements. Fakeddit is marked `NOT IMPLEMENTED` (no synthetic records).

#### 3. Train Multimodal Fusion Model
```powershell
# Fast feature-cached training with class-weighted loss:
python training/train.py --epochs 10 --batch_size 64
```

#### 4. Run Independent Research Evaluation
```powershell
# Evaluates test split, generates high-DPI confusion matrix & ROC curve, and logs to SQLite:
python training/evaluate.py --samples 0   # 0 = full test split
```

#### 5. Run Regression Tests
```powershell
# Run the automated label-independence and ML regression tests
.\run_tests.ps1
```

#### 6. Start Backend API
```powershell
.\run_backend.ps1
# Or directly:
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

#### 7. Start React Frontend Dashboard
```powershell
.\run_frontend.ps1
# Or directly:
cd frontend
npm run dev
```

Open `http://localhost:5173` in your web browser.

---

## 📊 Scientific Audit: Semester 1 Bugs Resolved

| Issue | Semester 1 Status | Semester 2 Resolution |
| :--- | :--- | :--- |
| **Label Leakage in Visual Embeddings** | Embeddings created from target labels (`visual_embeds[idx] = labels[idx] * ...`), yielding artificial 100% metrics. | Quarantined invalid checkpoints into `training/quarantined/`. Visual embeddings now strictly extracted from image pixel tensors via ResNet-18 with zero label dependence. Verified by `tests/test_ml_pipeline.py`. |
| **Dead LIAR Dataset URLs** | Outdated GitHub mirror returned `404: Not Found` (14-byte stubs). | Migrated to active mirror (`thiagorainmaker77/liar_dataset`). Verified download of all 12,791 rows across Train, Validation, and Test splits. |
| **Fabricated Learning Curves** | Hardcoded fallback arrays in `evaluate.py`. | Removed all fabricated metrics. Plots generated dynamically from genuine training histories. |
| **Hardcoded Frontend Metrics** | Static 88.42% accuracy displayed in old single-file `App.jsx`. | Dynamic API integration. All dashboard statistics and risk charts computed live from SQLite database records. |
| **Monolithic Single-File UI** | Single 860-line React component. | Modular multi-component architecture with dedicated pages for Dashboard, Analysis, Results, Agent Activity, History, Evaluations, Settings, and Project Info. |

---

## 📂 Project Directory Structure

```text
├── backend/
│   ├── agents/            # Upgraded 9 micro-agents (Base, Text, Image, Metadata, Emotion, Forgery, Fact, Decision, Report)
│   ├── api/               # FastAPI endpoints (/health, /analyze, /analysis/{id}, /history, /metrics, /export, /evaluations)
│   ├── database/          # SQLite relational connection (analyses, agent_results, evidence_sources, verified_facts)
│   ├── models/            # Deep learning wrappers (CLIP ViT-B/32, BLIP, DistilBERT)
│   ├── services/          # BlackboardOrchestrator coordinating execution
│   ├── uploads/           # User uploads and generated ELA diagnostic maps
│   ├── utils/             # UTF-8 SafeStreamHandler logger
│   ├── config.py          # Environment settings
│   └── main.py            # FastAPI Uvicorn application
├── frontend/
│   ├── src/
│   │   ├── api/           # apiClient.js communicating with FastAPI
│   │   ├── components/    # Sidebar, Header, VerdictBadge
│   │   ├── pages/         # Dashboard, Analyze, Results, AgentActivity, History, Evaluation, Settings, ProjectInfo
│   │   ├── App.jsx        # Root component with tab routing
│   │   └── index.css      # Dark theme & glassmorphic styling
│   ├── package.json       # Dependencies (React, Recharts, Lucide, Tailwind)
│   └── vite.config.js     # Reverse proxy to FastAPI port 8000
├── datasets/
│   ├── raw/               # Seed images & downloaded LIAR TSV splits
│   ├── processed/         # LIAR benchmark CSV splits, dataset_index.json manifest & evaluation_metrics.json
│   └── download_dataset.py# Resumable downloader with verified mirror URLs
├── training/
│   ├── train.py           # Corrected PyTorch MultimodalFusionClassifier trainer
│   ├── evaluate.py        # Evaluator generating publication-grade plots (Confusion Matrix, ROC Curve)
│   └── quarantined/       # Quarantined Semester 1 invalid artifacts
├── tests/
│   └── test_ml_pipeline.py# Automated regression tests verifying label independence
├── docs/
│   └── IMPLEMENTATION_STATUS.md # Complete upgrade documentation
├── run_all.ps1            # 1-click launcher for backend + frontend
├── run_backend.ps1        # Backend launcher
├── run_frontend.ps1       # Frontend launcher
├── run_tests.ps1          # Regression test launcher
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

---

## 🧪 Demonstration Presets (For Examination)

In the **Analyze News** view, four 1-click demonstration presets are provided for illustrative verification:
1. **Solar Blackout Rumor (Demonstration Hoax):** `NASA confirms 15 days of total darkness` + space flare image. Flagged as FAKE (~91% calibrated confidence) by NASA institutional fact refutation.
2. **Laboratory Organoids (Demonstration Authentic):** `Scientists have successfully grown fully functional mini-brains` + science brain image. Flagged as REAL (~91% calibrated confidence) with Nature journal corroboration.
3. **Hindi Misinformation (हिंदी दावा Demonstration):** `वैज्ञानिकों ने किया दावा: 5G टावर और वैक्सीन में छिपा है खतरनाक माइक्रोचिप`. Language Agent automatically detects Hindi script, performs English translation, and identifies conspiracy patterns.
4. **Medical Pseudoscience (Demonstration Fabricated):** `Drinking hot water with lemon cures all forms of cancer instantly`. Mayo Clinic citation refutes claim.

---

## ⚖️ Limitations & Ethical Notice

- **Decision-Support Orientation:** This system is engineered as an analytical aid for journalists and researchers, not an autonomous arbiter of truth.
- **Visual Congruence vs Truth:** Matching images indicate semantic relevance; they do not guarantee the underlying textual assertions are factual.
- **Social Media Metadata:** Absence of EXIF metadata is commonplace due to platform compression and does not alone establish fabrication.
