# Uplift Modeling — Causal ML for Marketing

> *Not "who will convert?" but "who will convert **because** of our campaign?"*

A production-grade implementation of uplift modeling using the **Hillstrom E-Mail Marketing dataset** — a real randomized controlled experiment with 64,000 customers. Built on Databricks with Delta Lake and MLflow.

---

## Business Problem

Standard response models rank customers by predicted conversion probability. The problem: a customer who always buys, whether or not we email them, wastes marketing budget and contributes nothing incremental. Worse, some customers are actively deterred by marketing — emailing them *hurts* revenue.

Uplift modeling estimates the **Conditional Average Treatment Effect (CATE)**:

```
τ(x) = E[Y(1) - Y(0) | X = x]
```

The causal effect of sending an email on conversion, for a customer with features x. This lets us identify four distinct segments and act on each differently.

---

## Dataset

**Hillstrom E-Mail Marketing** (Kevin Hillstrom, 2008)

| Property | Value |
|----------|-------|
| Rows | 64,000 customers |
| Treatment arms | No Email / Men's Email / Women's Email |
| Features | Recency, history, mens, womens, zip_code, newbie, channel |
| Outcomes | Visit, conversion, spend (2-week window) |
| Design | Randomized controlled experiment |

Treatment is binarized: any email = treated (1), no email = control (0).

**Raw ATE:**
- Conversion: +0.495 percentage points
- Visit: +6.088 percentage points
- Spend: +$0.597 per customer

Covariate balance confirmed — max SMD across all features: < 0.01 (well-randomized).

---

## Stack

| Component | Tool |
|-----------|------|
| Compute | Databricks (serverless) |
| Storage | Delta Lake + Unity Catalog |
| Experiment tracking | MLflow |
| Causal ML | `econml < 1.6.0` |
| Base models | XGBoost (regressor) |
| Language | Python (pandas, scikit-learn) |

---

## Notebooks

### `01_ingestion_eda.py`
- Downloads dataset directly via `urllib`
- Saves to Delta Lake
- Profiles treatment/control split, outcome rates, raw ATE
- Covariate balance check (SMD) to validate randomization
- Logs all stats to MLflow

### `02_meta_learners.py`
- Feature encoding (one-hot for categoricals, StandardScaler for numerics)
- Implements three meta-learners using `econml`:
  - **S-Learner** — single XGBRegressor with treatment as a feature
  - **T-Learner** — separate XGBRegressor per arm
  - **X-Learner** — cross-fitted pseudo-outcomes, propensity-weighted combination
- All base models: `XGBRegressor` (not classifier) — avoids probability calibration issues and produces continuous CATE estimates
- ATE sanity check: mean CATE ≈ raw ATE across all three learners
- Saves CATE estimates to Delta

### `03_evaluation_business.py`
- **Qini curves** implemented from scratch (avoids library convention differences)
- **AUUC** comparison across learners
- **4-segment classification**: Persuadables, Sure Things, Lost Causes, Sleeping Dogs
- **Revenue lift simulation**: Persuadables-only vs random targeting

---

## Results

### AUUC (Area Under Uplift Curve) — Test Set

| Learner | AUUC |
|---------|------|
| S-Learner | 15.08 |
| X-Learner | 20.72 |
| **T-Learner** | **30.03** ✓ |

T-Learner wins with this dataset. With balanced arms (~2:1 treated:control) and near-perfect overlap (propensity CV AUC = 0.49), the simpler two-model approach outperforms X-Learner's propensity weighting.

### ATE Sanity Check

| Learner | Mean CATE | Raw ATE |
|---------|-----------|---------|
| S-Learner | 0.00495 | 0.00495 |
| T-Learner | 0.00492 | 0.00495 |
| X-Learner | 0.00498 | 0.00495 |

All three learners recover the raw ATE within 0.00003 — strong internal validity.

### Customer Segments

| Segment | N | Conversion Rate | Avg CATE | Action |
|---------|---|----------------|----------|--------|
| Sure Things | 21,530 | 1.263% | +0.012 | Skip — convert anyway |
| Sleeping Dogs | 18,065 | 0.875% | −0.008 | Avoid — email hurts |
| Persuadables | 16,715 | 0.772% | +0.011 | ✅ Target |
| Lost Causes | 7,690 | 0.247% | +0.003 | Skip — won't convert |

**Key insight:** Sleeping Dogs have the *highest* conversion rate of any segment. A standard response model would target them first — and actively destroy revenue. Uplift modeling prevents this.

### Business Impact

Same budget: 16,715 emails sent.

| Strategy | Incremental CVR | Incremental Spend |
|----------|----------------|-------------------|
| Random targeting | 0.463 pp | $5,988 |
| **Uplift targeting** | **2.397 pp** | **$32,534** |

**5.4× revenue multiplier** from targeting Persuadables vs random targeting at the same budget.

---

## Key Technical Decisions

**Why XGBRegressor (not Classifier) for meta-learners?**
Classifiers output 0/1 predictions by default, causing CATE = Y(1) - Y(0) to be a binary difference rather than a continuous estimate. Regressors output smooth probability-like values, enabling meaningful CATE distributions and customer ranking.

**Why T-Learner outperforms X-Learner here?**
X-Learner's propensity weighting adds value when treatment arms are severely imbalanced. With 2:1 treated:control and propensity CV AUC of 0.49 (near-random assignment), the weighting is uninformative. T-Learner's simpler subtraction is more efficient.

**Why implement Qini from scratch?**
`causalml`, `sklift`, and `econml` use different Qini conventions (normalized vs unnormalized, different baseline definitions). Implementing from scratch ensures consistency and interpretability.

**Why not use the Criteo dataset (13.9M rows)?**
Criteo has extreme treatment arm imbalance: ~85% control, ~15% treatment, with only ~10K truly exposed users (treatment=1, exposure=1). Any sampling strategy either distorts the outcome distribution or starves the treated model. The Hillstrom dataset is a cleaner RCT with balanced arms and no exposure/assignment ambiguity.

---

## Causal Assumptions

This project relies on three standard causal inference assumptions:

1. **SUTVA** (Stable Unit Treatment Value Assumption) — one customer's email doesn't affect another's conversion. Plausible in e-commerce.
2. **Ignorability** — treatment assignment is independent of potential outcomes given X. Guaranteed by the RCT design (max SMD < 0.01).
3. **Positivity** — every customer has non-zero probability of being in either arm. Confirmed: propensity scores range [0.05, 0.95] with no trimming needed.

---

## Project Structure

```
uplift-modeling/
├── notebooks/
│   ├── 01_ingestion_eda.py
│   ├── 02_meta_learners.py
│   └── 03_evaluation_business.py
├── index.html          # GitHub Pages site
└── README.md
```

---

## References

- Hillstrom, K. (2008). *The MineThatData E-Mail Analytics and Data Mining Challenge*
- Künzel et al. (2019). *Metalearners for estimating heterogeneous treatment effects using machine learning*
- Radcliffe, N. (2007). *Using control groups to target on predicted lift*
- EconML documentation: https://econml.azurewebsites.net
