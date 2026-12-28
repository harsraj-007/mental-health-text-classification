# Mental Health Text Classification (NLP Pipeline)

End-to-end **7-class mental health text classification** benchmark built with Python, Pandas, Scikit-learn, and TF-IDF on the Kaggle **Sentiment Analysis for Mental Health** dataset (`Combined Data.csv`).

> Framed as an extension of traditional sentiment analysis (positive/negative/neutral) into 7 fine-grained psychological status categories: `Anxiety`, `Bipolar`, `Depression`, `Normal`, `Personality disorder`, `Stress`, and `Suicidal`.

---

## Key Highlights

- **Audited real data quality issues before modeling:**
  - `362` missing statements (heavily concentrated in minority classes — e.g., `124` from `Personality disorder`).
  - `13` corrupted `#NAME?` Excel formula-error rows and `1` row empty after cleaning.
  - `49` conflicting-label rows (`21` unique texts) and `1,603` normalized duplicate rows (**33.6%** of `Personality disorder` rows involved in duplicates!).
  - Cleaned, leak-free dataset: **`51,015` unique statements** (`40,812` train / `10,203` test, stratified 80/20, zero overlap verified).
  - Severe **`17.9×` class imbalance** (`Normal`: `16,017` vs. `Personality disorder`: `894`).
- **Discovered dataset length/source bias:** `Normal` posts have a median of **10 words** vs. **87–137 words** for all mental-health classes. A 1-feature Logistic Regression using **only word count** achieved **52.3% accuracy** (`Normal` recall: 92%, `Depression` recall: 79%, all other classes: 0%).
- **Replaced unvalidated accuracy focus with imbalanced & safety-aware metrics:** **Macro F1**, **Weighted F1**, and **`Suicidal` Recall** alongside Accuracy.
- **Built leak-free `sklearn.pipeline.Pipeline` workflows:** 5-fold stratified CV on `X_train` only (`X_test` untouched during tuning), optimizing `f1_macro`.

---

## Dataset

- Source: [Sentiment Analysis for Mental Health — Kaggle](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) (`Combined Data.csv`, `53,043` raw rows)
- Not committed to this repo. Download and place it at `data/Combined Data.csv`.

![Class Distribution](figures/class_distribution.png)
![Text Length by Class](figures/text_length_by_class.png)

---

## Methodology

1. **Minimal, task-aware text cleaning:** HTML unescaping, lowercasing, URL/HTML tag removal, and whitespace normalization. **Stopwords, pronouns (`i`, `me`), and negations (`not`, `don't`, `never`) are intentionally kept** because they carry critical psychological signal.
2. **Deduplication & stratified split:** Dropped nulls, `#NAME?`, conflicting-label texts, and normalized duplicates *before* an 80/20 stratified split (`random_state=42`). `LabelEncoder` fit on train only.
3. **Baseline (reproducing original setup):** Unigram `TfidfVectorizer(max_features=5000)` + `LogisticRegression`, `MultinomialNB`, and `RandomForestClassifier`.
4. **Grounded improvements:** `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=25000)` with:
   - `LogisticRegression`: 5-fold CV over `C ∈ {1.0, 2.0, 4.0}` and `class_weight ∈ {None, 'balanced'}` → best **`C=4.0, class_weight='balanced'`** (CV Macro F1: `0.7283 ± 0.0064`).
   - `MultinomialNB`: 5-fold CV over `alpha ∈ {0.05, 0.1, 0.5, 1.0}` → best **`alpha=0.05`** (CV Macro F1: `0.6039`).
   - `RandomForestClassifier`: `n_estimators=150, min_samples_leaf=2, class_weight='balanced_subsample'`.

---

## Results (`n = 10,203` unseen test rows)

| Model | Stage | Accuracy | Macro F1 | Weighted F1 | Suicidal Recall |
|---|---|---:|---:|---:|---:|
| Dummy (`most_frequent`) | Floor | 0.3139 | 0.0683 | — | 0.0000 |
| Word-count-only LR | Bias check | 0.5230 | 0.1878 | 0.4000 | 0.0000 |
| **Logistic Regression** | Baseline (Unigram 5k) | 0.7605 | 0.6845 | 0.7542 | 0.6538 |
| **Logistic Regression** | **Improved (Bigram 25k + Tuned)** | **0.7753** | **0.7264** | **0.7749** | **0.7234** |
| Naive Bayes | Baseline (Unigram 5k) | 0.6724 | 0.4900 | 0.6561 | 0.5405 |
| Naive Bayes | Improved (Bigram 25k + Tuned) | 0.7132 | 0.6005 | 0.7095 | 0.6651 |
| Random Forest | Baseline (Unigram 5k) | 0.6706 | 0.4475 | 0.6395 | 0.4586 |
| Random Forest | Improved (Bigram 25k + Balanced) | 0.7224 | 0.6253 | 0.7163 | 0.6124 |

**Best model gains (Improved LR vs. Baseline LR):**
- Accuracy: **`+1.48% pts`** (`0.7605 → 0.7753`)
- Macro F1: **`+0.0419`** (`0.6845 → 0.7264`)
- `Suicidal` Recall: **`+6.96% pts`** (`0.6538 → 0.7234`)
- Minority-class recall jumps: `Personality disorder` **`33% → 60%`**, `Stress` **`41% → 65%`**, `Bipolar` **`64% → 77%`**

![Model Comparison](figures/model_comparison.png)

### Confusion Matrices (Row-Normalized Recall %)
![Baseline Confusion Matrices](figures/baseline_confusion_matrices.png)
![Improved Confusion Matrices](figures/improved_confusion_matrices.png)

### High-Risk Class Threshold Analysis (`Suicidal`)
Lowering the predicted probability threshold trades precision for substantially fewer missed `Suicidal` posts (e.g., at `0.25`, Recall rises from `0.67` → **`0.86`**, cutting missed cases from `697` → **`298`**):

![Suicidal Threshold Trade-off](figures/suicidal_threshold_tradeoff.png)

---

## Key Insights: Interpretability & Error Analysis

- **Why Logistic Regression beat Naive Bayes and Random Forest:** Linear models excel on high-dimensional sparse TF-IDF matrices (`25k` columns, mostly zeros), produce calibrated probabilities for threshold tuning, and remain directly interpretable.
- **Upstream dataset artifacts surfaced by LR weights:** Top positive features confirmed real clinical terms (e.g., `anxiety`, `restless`, `bipolar`, `manic`, `lithium`, `suicidal`), **and** exposed upstream Kaggle preprocessing artifacts: pre-lemmatized tokens (`wa`, `ha`, `doe`), UTF-8 mojibake (`ðÿ`, `iâ`), platform boilerplate (`rt`, `view poll`, `tl dr`), and `avpd` dominating `Personality disorder`.
- **Error analysis on `Suicidal` (`2,126` test rows):** Improved LR missed `588` (**27.7%**): `451` (**21.2%**) predicted as `Depression` and `110` (**5.2%**) as `Normal`. Reverse `Depression → Suicidal`: `679`. Sample `Suicidal → Normal` errors include ambiguous/noisy entries (e.g., short tweets or general psychology questions), highlighting label noise and bag-of-words limitations.

---

## How to Run Locally

```bash
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# Place Combined Data.csv inside data/
jupyter notebook notebooks/mental_health_nlp.ipynb
```

---

## Limitations & Future Work

- **Not a clinical tool:** Social-media text classification is strictly for educational/research benchmarking — never for medical diagnosis or unsupervised screening.
- **Bag-of-words limits:** TF-IDF ignores long-range context, subtle negation, and sarcasm.
- **Next steps:**
  1. Benchmark `ComplementNB` and `LinearSVC` as additional imbalanced sparse-text baselines.
  2. Fix upstream UTF-8 mojibake / pre-lemmatization inconsistencies and evaluate source-aware splits to control for length bias.
  3. Fine-tune a pretrained transformer (`DistilBERT` / `RoBERTa` / `MentalBERT`) on GPU to better separate `Depression` vs. `Suicidal` context.