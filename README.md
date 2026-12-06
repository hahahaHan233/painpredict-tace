# PainPredict-TACE

Preprocedural risk model for clinically relevant pain after transarterial chemoembolization (TACE).

The model can be used in a browser, in English or Chinese, at the [PainPredict-TACE calculator](https://hahahahan233.github.io/painpredict-tace/). Enter preprocedural NRS, D-dimer, AFP and albumin; the page returns the probability of NRS ≥ 4 at 24 hours. The calculation uses the published equation and stays in the browser, so the entered values are not uploaded. The page is for research use and is not a clinical decision tool.

PainPredict-TACE estimates the probability that a patient will report a numeric rating scale (NRS) pain score of **4 or higher at 24 hours after TACE**. It uses four routinely available preprocedural measurements: preprocedural NRS, D-dimer, alpha-fetoprotein (AFP) and albumin. The model is a ridge (L2-penalized) logistic regression. It can be used through a Python API, a command-line tool, a closed-form equation or a printed nomogram.

> **Research use only.** The model was developed in a single centre and assessed by repeated internal validation. It has not been externally validated or evaluated prospectively, and it should not be used on its own to make clinical decisions.

![Analysis workflow](figures/png/figure0_workflow.png)

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Web calculator](#web-calculator)
- [Input variables](#input-variables)
- [Model performance](#model-performance)
- [Equation and nomogram](#equation-and-nomogram)
- [Reconstructing a prediction](#reconstructing-a-prediction)
- [Figures](#figures)
- [Validating the model specification on your own data](#validating-the-model-specification-on-your-own-data)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Data availability](#data-availability)
- [Citation and license](#citation-and-license)

## Installation

Python 3.9 or later is required. The packaged model was serialized with scikit-learn 1.5.1, which is pinned in the dependencies.

```bash
git clone https://github.com/hahahaHan233/painpredict-tace.git
cd painpredict-tace
pip install -e .
```

To run the tests:

```bash
pip install -e ".[test]"
pytest
```

## Quick start

### Command line

```bash
painpredict predict examples/example_patients.csv -o predictions.csv
```

The output keeps every input column and adds two columns:

| Column | Meaning |
| --- | --- |
| `predicted_risk` | Predicted probability of NRS ≥ 4 at 24 hours |
| `above_threshold` | `True` when `predicted_risk` ≥ 0.20, the operating point reported below; change it with `--threshold` |

Run `painpredict --help` to list all commands.

### Python

```python
import pandas as pd
from painpredict import predict_risk

patients = pd.DataFrame(
    {"Pre_PainScore": [0, 2], "D-dimer": [120, None], "AFP": [3.1, 12.4], "Albumin": [44.0, 33.8]}
)
predict_risk(patients)
#    predicted_risk  above_threshold
# 0        0.067245            False
# 1        0.356812             True
```

`painpredict.model_card()` returns the coefficients, preprocessing settings and development summary as a dictionary. `painpredict.load_model()` returns the underlying scikit-learn pipeline.

## Web calculator

An English and Chinese calculator is published at:

**<https://hahahahan233.github.io/painpredict-tace/>**

The page loads [`model_card.json`](src/painpredict/assets/model_card.json) and evaluates the published equation locally. Predictor values are not uploaded. Preprocedural NRS is required and must be an integer from 0 to 10. D-dimer, AFP and albumin may be left blank; the page then applies the same median imputation, missing indicator and capping rules as the Python model. Impossible entries block calculation. Unusual magnitudes and values outside the development range produce a warning, and the result states the value the model actually uses. The 0.20 display is the reported operating point, not a treatment recommendation.

To preview the page locally:

```bash
python scripts/build_web.py
python -m http.server 8000 --directory site
```

Then open <http://127.0.0.1:8000/>.

## Input variables

Column names are case-sensitive.

| Column | Variable | Unit | Missing values |
| --- | --- | --- | --- |
| `Pre_PainScore` | Preprocedural pain | NRS, 0–10 | Not allowed |
| `D-dimer` | D-dimer | ng/mL | Allowed |
| `AFP` | Alpha-fetoprotein | ng/mL | Allowed |
| `Albumin` | Albumin | g/L | Allowed |

Notes:

- Measurements should be taken before the procedure.
- A missing D-dimer, AFP or albumin value is replaced by the development-cohort median, and a missing-indicator term is added, exactly as during model development. A recorded zero is kept as zero.
- Each laboratory value is capped at the bounds learned during development. The full caps, medians, intercept and coefficients are in [Reconstructing a prediction](#reconstructing-a-prediction). One albumin entry of 337.3 g/L in the development file was a decimal-point error and is stored as 33.73 g/L. The remaining maximum is 48.9 g/L.
- In the development cohort preprocedural NRS ranged from 0 to 3. Higher values are accepted, but the predicted risk is then an extrapolation and a warning is issued.
- The D-dimer unit convention (FEU or DDU) was not specified in the source records. Check that your laboratory reports values on a comparable scale.

## Model performance

The model was developed on **356 records, 74 (20.8%) with NRS ≥ 4 at 24 hours**. Performance was estimated with out-of-fold (OOF) predictions from repeated nested cross-validation: 5 repeats of stratified 5-fold outer validation with 4-fold inner tuning of the penalty. Capping, imputation, scaling and tuning were fitted only within training folds. The 95% confidence intervals come from 2,000 record-level bootstrap resamples. Version 1.1.0 refits the same specification after correcting one albumin entry from 337.3 g/L to 33.73 g/L.

| Metric | Estimate (95% CI) |
| --- | --- |
| AUC | 0.799 (0.730–0.862) |
| PR-AUC | 0.588 (0.473–0.714) |
| Brier score | 0.120 (0.098–0.145) |
| Calibration intercept | 0.008 (−0.404 to 0.452) |
| Calibration slope | 1.013 (0.755–1.329) |
| Sensitivity at risk ≥ 0.20 | 71.6% (60.7–81.5) |
| Specificity at risk ≥ 0.20 | 77.7% (73.0–82.6) |
| PPV at risk ≥ 0.20 | 45.7% (36.4–54.6) |
| NPV at risk ≥ 0.20 | 91.3% (87.3–94.8) |

Comparison with other models:

- **Preprocedural pain alone.** Against a model using preprocedural NRS only (AUC 0.656), the four-variable model improved the paired AUC by **+0.143 (0.054 to 0.238)** and reduced the Brier score by **0.0123 (0.0014 to 0.0238)**. At the 0.20 threshold, the net-benefit difference versus the pain-only L1 model was **0.0225 (95% CI −0.0028 to 0.0485)**. That interval includes zero. Among the reported thresholds from 0.05 to 0.40, the intervals excluded zero only at 0.15 and 0.30. A positive decision-curve point estimate is not demonstrated clinical benefit. The eight thresholds are in [`results/net_benefit_vs_pain_only.csv`](results/net_benefit_vs_pain_only.csv).
- **Six-variable model.** Adding age and Child-Pugh grade did not improve performance: the four-variable model's paired ΔAUC against the six-variable model was −0.0001 (95% CI −0.014 to 0.012). The four-variable model was chosen because it met the lock criteria for discrimination, probability error, calibration and net benefit with the fewest predictors. Those criteria were applied when the model was locked. They were not a protocol written before the cohort was analysed.
- **Other approaches.** Penalized logistic, random-forest and gradient-boosting models using all 24 eligible candidate variables did not outperform the four-variable model.
- **Selection inside the validation.** The four predictors were chosen on this cohort, so the fixed-model AUC can be optimistic. Repeating the screen inside each outer training fold, after the albumin correction, gave an AUC of 0.782 (0.708–0.847). The fixed model was higher by 0.017 (0.007–0.029). That difference covers the screening step only. The procedure is in `painpredict.selection`. Cohort-level summaries, with no row-level predictions, are in [`results/selection_inclusive_performance.csv`](results/selection_inclusive_performance.csv).

The full tables are in [`results/`](results).

| Predictor | Odds ratio per SD (95% CI) |
| --- | --- |
| Preprocedural NRS | 2.00 (1.64–2.57) |
| D-dimer | 1.50 (1.21–1.88) |
| Alpha-fetoprotein | 1.35 (1.05–1.68) |
| Albumin | 0.74 (0.56–0.94) |

These are predictive associations within the model, not causal effects.

## Equation and nomogram

The delivered probability of NRS ≥ 4 at 24 hours is

```
probability = 1 / (1 + exp(-linear predictor))
```

`painpredict.formula_risk()` implements the calculation below, and the tests check that it matches the fitted pipeline and the browser calculator. The same numbers are in [`results/raw_scale_equation.csv`](results/raw_scale_equation.csv) and in [`model_card.json`](src/painpredict/assets/model_card.json).

## Reconstructing a prediction

These parameters are sufficient to reconstruct a delivered prediction without any other table. Coefficients are on the raw predictor scale. Standardization is already incorporated and must not be applied again.

**Intercept:** −0.33341349551364075.

| Predictor | Unit | Lower cap | Upper cap | Value used when missing | Raw-scale coefficient | Missing-indicator coefficient |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Preprocedural NRS | score | none | none | see note | 1.2952658153313041 | none |
| D-dimer | ng/mL | −374 | 962 | 226 | 0.001626703861688626 | −1.3509664129479282 |
| AFP | ng/mL | −86.6875 | 152.5725 | 5.23 | 0.005088917031549282 | −0.06349390783881427 |
| Albumin | g/L | 22.65 | 55.45000000000001 | 39.9 | −0.05698572133726265 | −2.095190645362844 |

Let `N*`, `D*`, `A*` and `L*` be the values used for preprocedural NRS, D-dimer, AFP and albumin. Let `I_D`, `I_A` and `I_L` be 1 when that laboratory value was missing and 0 otherwise.

```
linear predictor = -0.33341349551364075
                   + 1.2952658153313041   x N*
                   + 0.001626703861688626 x D*
                   + 0.005088917031549282 x A*
                   - 0.05698572133726265  x L*
                   - 1.3509664129479282   x I_D
                   - 0.06349390783881427  x I_A
                   - 2.095190645362844    x I_L
```

Apply the parameters in this order:

1. Require an observed preprocedural NRS. The web calculator rejects a blank NRS. Every development record had an observed NRS from 0 to 3, so the fit has no NRS missing-indicator. The packaged pipeline would substitute 0 if NRS were missing; that substitution was not represented in development and must not be treated as a measured score of 0. NRS is not capped. Scores above 3 are extrapolations.
2. For each laboratory value, keep a recorded number, including zero. Clip an observed value to its lower and upper caps. If the value is missing, use the median in the table and set its missing indicator to 1. Do not code a missing value as zero.
3. Add the intercept, the four processed values times their raw-scale coefficients, and the three missing indicators times their coefficients.
4. Convert the linear predictor with the logistic function above.

The D-dimer and AFP lower caps are mathematical bounds of the fitted capper, not acceptable clinical ranges. The D-dimer FEU/DDU convention was not specified in the source records. The missing-indicator coefficients were estimated from 27 records with missing D-dimer, 21 with missing AFP and one with missing albumin. The albumin indicator is therefore unstable; a measured albumin value should be obtained whenever possible.

This is the delivery equation. Out-of-fold performance used capping, imputation and indicators fitted inside each training fold, not these fixed delivery values.

**Example 1: all four values observed.** Preprocedural NRS = 1, D-dimer = 500 ng/mL, AFP = 25 ng/mL, albumin = 40 g/L. No value is capped, and every missing indicator is 0.

```
linear predictor = -0.33341349551364075
                   + 1.2952658153313041 x 1
                   + 0.001626703861688626 x 500
                   + 0.005088917031549282 x 25
                   - 0.05698572133726265 x 40
                 = -0.3770016770397975

probability = 0.40685025916282713
```

**Example 2: missing D-dimer.** The other inputs stay the same. Use D-dimer = 226 ng/mL and `I_D = 1`; the other missing indicators stay 0.

```
linear predictor = -2.1736849480904095
probability = 0.10213860466480877
```

Example 2 shows the arithmetic. It does not establish that a prediction is reliable when a measurement is missing.

### Nomogram

![Nomogram](figures/png/figure6_nomogram.png)

To redraw the nomogram, run `painpredict nomogram -o figures`. Files are written to `figures/png`, `figures/pdf` and `figures/svg`.

## Figures

Figures are grouped by file type under [`figures/png`](figures/png), [`figures/pdf`](figures/pdf) and [`figures/svg`](figures/svg).

| Figure | Content |
| --- | --- |
| 0 | Analysis workflow |
| 1 | Descriptive predictor–outcome associations. These were not used to select variables. |
| 2 | Predictor eligibility and selection frequency across 25 outer-training L1 fits |
| 3 | OOF AUC and Brier score of all candidate models |
| 4 | OOF ROC, precision–recall, calibration and decision curves of the final model |
| 5 | Coefficients, permutation importance, SHAP and accumulated local effects |
| 6 | Points nomogram |

Figures 1–5 were produced from individual-level data and are provided as released. Figures 0 and 6 can be regenerated with `python scripts/make_figures.py`.

<p align="center">
  <img src="figures/png/figure3_model_comparison.png" width="48%" alt="Model comparison">
  <img src="figures/png/figure4_oof_diagnostics.png" width="48%" alt="OOF diagnostics">
</p>

## Validating the model specification on your own data

The `validate` command repeats the same development procedure (repeated nested cross-validation of the four-variable ridge model) on a CSV that you supply. The CSV must contain the four predictors and the outcome, given either as `event` (0/1) or as `nrs_24h` (0–10, where event means NRS ≥ 4).

```bash
painpredict validate my_cohort.csv -o runs/my_cohort --repeats 5 --bootstrap 2000
```

This writes `performance.csv`, `oof_predictions.csv` and `fold_audit.csv`. Add `--fit-final` to also refit the model on all rows and save it as `model.joblib`. You can then score new data with that refitted model using `painpredict predict --model`.

To validate the published model itself on an external cohort, score that cohort with `painpredict predict` and compare the predictions with the observed outcomes using `painpredict.validation.bootstrap_performance`.

### Synthetic demonstration data

[`examples/synthetic_cohort.csv`](examples/synthetic_cohort.csv) contains 356 **synthetic** rows. Their distributions resemble the published cohort summary, and the outcomes were generated from the published equation. The rows do not correspond to any patient, and metrics computed on them have no clinical meaning. To create a new synthetic cohort:

```bash
painpredict synth -o synthetic.csv -n 500 --seed 7
painpredict validate synthetic.csv -o runs/demo --repeats 1 --bootstrap 200
```

## Repository layout

```
src/painpredict/      Python package (prediction, validation, nomogram, CLI)
  assets/             Fitted pipeline (model.joblib) and model_card.json
results/              Cohort-level result tables from the development study
figures/              Paper figures, one folder per format
  png/ pdf/ svg/
examples/             Example input and synthetic demonstration cohort
web/                  Bilingual calculator source
scripts/              Figure regeneration and static-site build
tests/                Python and browser-model tests (synthetic data only)
```

## Limitations

- The model was developed in a single centre with 74 outcome events. Its performance in other populations, procedures or analgesic protocols is unknown.
- It was validated only internally, by repeated nested cross-validation. No temporal or external validation has been performed.
- It has not been evaluated in a prospective impact study. The 0.20 operating point is descriptive and is not a recommended treatment threshold. The net-benefit difference versus the pain-only model at this threshold has a confidence interval that includes zero.
- The coefficients describe predictive associations, not causal mechanisms.
- The highest preprocedural NRS in the development cohort was 3, and no patient reported NRS 8–10 at 24 hours.

## Data availability

Individual-level patient data are not publicly available because of ethical and privacy restrictions. The repository contains only cohort-level summaries, the fitted model and synthetic data. Reasonable requests for data access may be directed to the corresponding author of the accompanying article.

## Citation and license

If you use this model, please cite the accompanying article; the citation will be added here on publication. Citation metadata for the software is in [`CITATION.cff`](CITATION.cff).

The code is released under the [MIT License](LICENSE). The figures and result tables are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
