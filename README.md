# ML Interview Exercise

## Overview
This repository contains a small dataset of questions and associated tags. The goal is to build an end-to-end machine learning model that can predict relevant tags for a new, unseen question.

This is intended to be a **collaborative discussion** where we explore your solution together. We are interested in how you think, reason, and make tradeoffs—not in perfection.

## Timeline
- You will receive this exercise **one day before** your interview
- Please complete the exercise **before** the interview
- During the 1-hour interview, you'll walk us through your solution and discuss your approach

## The Task
Build an end-to-end model that predicts one or more tags given a question. This includes:
- Data exploration and preprocessing
- Model training
- Evaluation
- Ability to make predictions on new questions

### Example
Given a new question like: *"What is the cost per semester?"*  
Your model should predict relevant tags such as: `cost`, `per-semester`, or similar.

---

## Solution

### Problem Framing

After inspecting the data I identified two fundamentally different tag types, each requiring a different strategy:

| Tag Type | Example | Strategy |
|---|---|---|
| **Semantic tags** | `cost`, `admissions`, `transfer` | Trained classifier (TF-IDF + Sentence Embeddings) |
| **NER tags** | `ner-school_temple university`, `ner-date_2022` | Rule-based entity string matching |

Mixing both into a single classifier degrades semantic tag quality: NER tags are extremely sparse per entity, and their signal is already encoded verbatim in the question text.

### Pipeline Architecture

```
Raw Question
 ├── Stage 1 — NER Extractor
 │     Verbatim entity-string lookup → ner-* tags
 │
 └── Stage 2 — Semantic Classifier
       ├── TF-IDF (unigrams + bigrams)    ← keyword precision
       │    └── MaxAbsScaler              ← normalise to same scale as embeddings
       └── Sentence Embeddings (MiniLM)   ← paraphrase generalisation (L2-normed)
            └── concatenated
                 └── OvR Logistic Regression (class_weight=balanced)
                      └── Per-label threshold tuning (on val set)
                           └── Final tag set
```

### Key Design Decisions

| Concern | How it is handled |
|---|---|
| Evaluation stability | Train / Val / Test (70/15/15) with **iterative stratification** (Sechidis 2011) |
| Data leakage | Thresholds tuned on **validation set only**; metrics reported on held-out **test set** |
| Scale mismatch | **MaxAbsScaler** on TF-IDF; MiniLM embeddings already L2-normalised |
| Class imbalance | `class_weight='balanced'` in LogisticRegression + per-label threshold tuning |
| Label filtering | Labels with `< 5` training positives removed **after splitting** (no leakage) |
| Hybrid justified? | **Ablation study**: TF-IDF-only vs Embeddings-only vs Hybrid — results compared side by side |
| Error transparency | Per-label FP / FN breakdown with annotation of over- and under-predicted labels |

### Why Hybrid Features?

| Feature | Strength | Weakness |
|---|---|---|
| TF-IDF bigrams | Precise keyword matching, fast | Fails on paraphrases (`cost` vs `price`) |
| Sentence Embeddings | Semantic similarity across phrasing | May miss rare domain keywords |
| **Hybrid (concat)** | Both strengths | Slightly higher dimensionality |

Example: *"How much will I pay each term?"* and *"What is the cost per semester?"* map to the same embedding neighbourhood, so both correctly receive the `cost` tag — even though they share no words.

### Evaluation Metrics

- **Micro F1** — primary metric; treats every label occurrence equally
- **Macro F1** — penalises poor performance on rare labels; useful for monitoring drift
- **Hamming Loss** — fraction of individual label predictions that are wrong; most intuitive for end users
- **Per-label FP / FN** — identifies whether a label is over-predicted (raise threshold) or under-predicted (too rare to learn)

### Future Work

| Priority | Improvement | Expected Gain |
|---|---|---|
| High | Fine-tune DistilBERT (multi-label head) | Best paraphrase generalisation |
| High | Proper NER model (GLiNER / spaCy) | Catch entities not verbatim in question text |
| Medium | k-NN retrieval fallback for unseen questions | Zero-shot handling of new labels |
| Medium | Ensemble: SVC + LR + retrieval vote | Consistent small metric gains |
| Low | Online / continual learning | Production drift handling |

---

## Repository Structure

```
.
├── data/
│   └── question-tags-sample-data.csv   # 5,000 question-tag pairs
├── artefacts/
│   └── model_artefacts.pkl             # Trained model + all components (generated on run)
├── solution.ipynb                      # Complete solution notebook
├── requirements.txt                    # Python dependencies (pinned)
├── venv/                               # Python 3.11 virtual environment
└── README.md
```

Generated plots (saved alongside the notebook):

| File | Description |
|---|---|
| `eda_overview.png` | Tag frequency, long tail, tags per question, question lengths |
| `tag_cooccurrence.png` | Co-occurrence heatmap (top 20 semantic tags) |
| `ablation_comparison.png` | TF-IDF vs Embeddings vs Hybrid metrics |
| `threshold_tuning.png` | Fixed vs per-label threshold comparison |
| `error_analysis.png` | F1 vs support, FP vs FN scatter, F1 distribution |

---

## Running the Solution

### Prerequisites
- Python 3.11 (required — `torch 2.2.2` has no wheel for Python 3.14)
- Homebrew (macOS) or equivalent for installing Python 3.11

### Setup

```bash
# Install Python 3.11 if not already available (macOS)
brew install python@3.11

# Clone and enter the repo
git clone <your-fork-url>
cd ml-interview-exercise--candidate

# Create and activate virtual environment
python3.11 -m venv venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\activate           # Windows

# Install all dependencies
pip install -r requirements.txt
```

### Run the notebook

```bash
source venv/bin/activate
jupyter notebook solution.ipynb
```

Or execute non-interactively (re-runs all cells and overwrites outputs):

```bash
jupyter nbconvert --to notebook --execute solution.ipynb --output solution.ipynb
```

### Quick prediction (after the notebook has been run once)

```python
import pickle
from solution import QuestionTagPredictor  # or copy the class definition

with open('artefacts/model_artefacts.pkl', 'rb') as f:
    artefacts = pickle.load(f)

predictor = QuestionTagPredictor(**artefacts)
print(predictor.predict_one("What is the cost per semester?"))
# e.g. ['cost', 'how-to-find', 'tuition']
```

---

## Dataset

Located at `data/question-tags-sample-data.csv`

| Column | Description |
|---|---|
| `question` | Raw text of the question (informal, short, ~8 words median) |
| `tags` | Colon-delimited tag string, e.g. `:cost:tuition:program:` |

**Tag types observed:**
- Semantic tags — `cost`, `admissions`, `transfer`, `financial-aid`, …
- NER tags — `ner-school_temple university`, `ner-date_2022`, `ner-software-program_vmware`, …

---

## What We Value
During the solution walkthrough, we're interested in understanding:
- How you approached the problem
- Your decision-making process and tradeoffs
- How you evaluate and interpret results

We care more about your reasoning than perfect code or metrics.

We are **not** evaluating:
- Speed or time to completion
- Memorization of APIs or syntax
- State-of-the-art model performance
- Production-ready code

## During the Interview
Be prepared to:
- Run your solution and demonstrate predictions
- Walk through your code and explain your approach
- Discuss what worked, what didn't, and why
- Answer questions about alternative approaches
- Discuss what you would do differently with more time or resources

## Notes
- **Perfection is not expected**—we know you have limited time
- Focus on demonstrating your thought process rather than achieving the best possible metrics
- It's completely fine to acknowledge limitations or areas for improvement

## Questions?
If you have any questions before the interview, please don't hesitate to reach out to saumil.patel@gravyty.com.

We're looking forward to discussing your solution!
