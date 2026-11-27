# Dubai Traffic Safety: Geospatial Hotspot & Severity Risk Intelligence Engine

**Author:** Guma Adolf | Founder & Lead Data Architect, NG Advisory Co.  
**Live Interactive App:** [ng-advisory-co.streamlit.app](https://ng-advisory-co.streamlit.app)  
**LinkedIn:** [linkedin.com/in/gumadolf](https://www.linkedin.com/in/gumadolf)  
**Strategic Alignment:** Dubai Traffic Safety Strategy | Smart Mobility & Emergency Dispatch Triage  

---

## Executive Summary

![Dubai Traffic Safety Executive Summary](./Dubai_Traffic_Incident_Executive_Summary.jpeg)

---

## Project Overview

Traffic incidents across rapidly growing metropolitan hubs create both severe safety risks and costly road network delays, yet raw incident logs are heavily imbalanced toward minor collisions—making severe-crash triage difficult without targeted spatial and temporal modeling. This project presents an end-to-end Python data analytics, geospatial clustering, and machine learning workflow built on **23,472 cleaned Dubai traffic incident records** to identify high-risk corridors, peak operational hours, and severe-incident predictors.

Exploratory temporal analysis revealed clear operational patterns aligned with Dubai's commuter rhythm and the 2019 UAE Sunday–Thursday workweek. Incident volume builds steadily through midday and peaks at **18:00** during the evening rush commute, while **Thursday** records the highest weekly incident count ahead of weekend travel. Across the full dataset, severe incidents represent **5.74%** of logged events, establishing a substantial class imbalance that shaped every downstream modeling and evaluation choice.

To capture geographic risk regimes beyond raw latitude and longitude (`acci_x`, `acci_y`), **K-Means spatial clustering (`k = 3`)**—validated via Elbow inertia and Silhouette analysis—segmented Dubai's road network into three distinct zones: the dense northern and central urban core (**Cluster 0**, `5.97%` severe rate), the southern and western metro commuter corridor (**Cluster 1**, `5.12%` severe rate), and the eastern outlying/Hatta highway corridor (**Cluster 2**). Cluster 2 exhibited an **18.84% severe crash rate**—more than **3×** the citywide baseline—highlighting elevated crash severity along high-speed inter-emirate corridors.

Baseline classification models (Decision Tree, Random Forest, and XGBoost) trained solely on raw coordinates and basic time features achieved modest discrimination (`ROC-AUC < 0.60`). Incorporating domain-engineered features—including rush-hour and nighttime indicators, distance from central Dubai, spatial cluster assignments, and grouped incident categories—lifted **Random Forest (`RF v2`) ROC-AUC from `0.5861` to `0.6881`**. Finally, tuning the probability decision threshold from `0.50` to `0.55` improved severe-class **F1 to `0.1638`** and reduced false-positive alerts by over half (`1,172` vs. `2,443` flagged incidents) while still capturing **43.87%** of severe incidents.

---

## Full Key Findings

### 1. Temporal & Incident Volume Patterns
* Dataset Scope: Analyzed **23,472** cleaned Dubai traffic incident records across the 2019 UAE Sunday–Thursday workweek
* Peak Incident Hour (`18:00`): Incident frequency climbs steadily from morning through afternoon (`12:00–18:59`) and peaks during the **18:00** evening commuter rush, while overnight hours (`02:00–05:00`) see the lowest volume
* Peak Incident Day (`Thursday`): Thursday logs the highest weekly incident volume ahead of weekend travel, whereas Friday sees the lowest incident volume
* Severe Class Imbalance: Severe incidents represent **5.74%** of all records (`94.26%` non-severe), requiring class-weighted training and threshold optimization rather than raw accuracy

### 2. Geospatial Hotspot Clustering (`K-Means, k = 3`)
* Cluster 0 — Northern & Central Urban Core (`5.97%` Severe Rate): Centered at `~25.22°N, 55.35°E` across Deira, Bur Dubai, Downtown, and adjacent interchanges—high incident density with severity aligned to the citywide baseline
* Cluster 1 — Southern & Western Metro Corridor (`5.12%` Severe Rate): Centered at `~25.06°N, 55.18°E` along southwest arterial routes toward Dubai Marina and Jebel Ali—high commuter volume with the lowest relative severity share
* Cluster 2 — Eastern Outlying / Hatta Highway Corridor (`18.84%` Severe Rate): Centered at `~24.83°N, 55.92°E` stretching southeast toward Hatta and the southern Al Ain corridor—exhibits more than **3×** the citywide severe crash rate, signaling elevated fatality/injury risk on high-speed inter-emirate highways

### 3. Model Progression & Decision Threshold Optimization
* Baseline Models (`ROC-AUC < 0.60`):
  * Decision Tree: `ROC-AUC = 0.5674` | Severe Precision = `0.0749` | Severe Recall = `0.4238` | Severe F1 = `0.1273` (`114` true positives, `155` false negatives, `1,408` false positives across `N = 4,695` test cases)
  * Random Forest (Baseline): `ROC-AUC = 0.5861` | Severe Precision = `0.0834` | Severe Recall = `0.3197` | Severe F1 = `0.1323`
  * XGBoost (`scale_pos_weight = 16.42`): `ROC-AUC = 0.5605` | Severe Precision = `0.0717` | Severe Recall = `0.3309` | Severe F1 = `0.1179`
* Feature-Engineered Random Forest (`RF v2`): Adding rush-hour/night indicators, distance from central Dubai, `geo_cluster`, and grouped incident categories improved discrimination from `0.5861` to **`ROC-AUC = 0.6881`**
* Operational Threshold Tuning (`0.50` → `0.55`):
  * Raising the classification probability threshold from `0.50` to **`0.55`** lifted severe-class **F1 to `0.1638`**
  * Cut total flagged severe alerts by **52%** (from `2,443` down to `1,172` alerts) while retaining **`43.87%` severe-incident recall**, balancing emergency dispatch capacity against missed high-severity crashes

---

## Reproducibility, Validation & Usage Guide

### 1. Environment & Core Imports
This notebook is built in Python using standard scientific computing, geospatial clustering, and gradient-boosted/ensemble machine learning libraries:
* Data & Numerical Computing: `pandas`, `numpy`
* Clustering, Modeling & Metrics: `scikit-learn` (`KMeans`, `silhouette_score`, `DecisionTreeClassifier`, `RandomForestClassifier`, `roc_auc_score`, `precision_recall_fscore_support`), `xgboost`
* Diagnostics & Visualization: `matplotlib`, `seaborn`

*Tip:* Add a `requirements.txt` pinning tested package versions so collaborators can reproduce the exact environment cleanly.

### 2. Recommended Execution Workflow
Run the notebook sequentially from top to bottom (`Kernel -> Restart & Run All`) to preserve state dependencies across stages:
1. Data Cleaning & Schema Verification: Filter invalid/missing records to reach the `23,472` analysis dataset and verify consistent `snake_case` column naming.
2. Feature Engineering: Construct temporal indicators (`hour`, day-of-week features aligned to the UAE calendar), spatial features (`acci_x`, `acci_y`, distance/corridor features), and grouped incident categories once in their dedicated cells before modeling.
3. Unsupervised Spatial Segmentation: Fit `KMeans` (`k = 3`) after inspecting Elbow inertia and Silhouette scores to assign `geo_cluster` zones.
4. Supervised Training & Threshold Calibration: Train baseline classifiers and `RF v2` on the training split, evaluate on the held-out test set (`N = 4,695`), and tune the classification threshold (`best_row['threshold']`, evaluated at `0.55`) using `float(best_row['threshold'])` so downstream artifacts stay synchronized.

### 3. Validation & Sanity Checks
Rather than treating model outputs as final on a `5.74%` severe-class dataset, the workflow relies on targeted checks:
* Data Integrity Checks: Confirm row counts, non-null target/coordinate fields, and expected category distributions after preprocessing.
* Clustering Diagnostics: Cross-check inertia curves against Silhouette scores across candidate `k` values before locking in `k = 3`.
* Imbalance-Aware Evaluation: Track `ROC-AUC`, severe-class precision, severe-class recall, F1-score, and confusion-matrix trade-offs (`1,172` vs. `2,443` alerts at threshold `0.55`) instead of overall accuracy.

### 4. Adapting & Modifying for New Data or Scenarios
If another analyst or stakeholder adapts this notebook to a newer traffic log or a different city/corridor:
* Adjusting Spatial Granularity: Modify `n_clusters` in `KMeans` if road network scale or regional boundaries require finer or coarser zones, then re-check cluster severe rates.
* Calibrating Operational Thresholds: Re-run the threshold-tuning step when dispatch capacity or false-alarm tolerance changes—because the saved threshold pulls from `float(best_row['threshold'])`, updated tuning results propagate cleanly without manual edits.
* Extending Features: Add new domain features (e.g., weather, road speed limits, or incident sub-types) in the feature-engineering stage and re-run from that cell onward to compare `ROC-AUC` and severe-class F1 against `RF v2`.

---

## Repository Structure

```text
dubai-traffic-incidents-analysis/
├── Traffic_Incidents.ipynb                       # End-to-end EDA, K-Means clustering, ML & threshold tuning
├── Dubai_Traffic_Incident_Executive_Summary.jpeg # One-page executive briefing visual
├── .gitignore                                    # Ignored local/environment files
└── README.md                                     # Project documentation & key findings
