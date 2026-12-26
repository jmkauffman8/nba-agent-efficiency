# NBA Agent & Agency Contract Efficiency

**What is an NBA free agent worth — and which representation portfolios tend to exceed those market expectations?**

NBA contract negotiations are often judged by the size of the deal. But a large contract is not necessarily an unusually strong contract: compensation also reflects player ability, age, career trajectory, the salary cap, and the market at the time of signing.

This independent research project builds a machine learning benchmark for NBA free-agent compensation, compares actual contracts with model-estimated market values, and examines whether those differences persist across agents and agencies.

**Jacob Kauffman** · Independent sports analytics research · NBA free agency, 2021–2026

[Key findings](#key-findings) · [Visualizations](#visualization-gallery) · [Methodology](#methodology) · [Reproduce the analysis](#reproduce-the-analysis)

---

## Key findings

| 750 | 729 | 33 | 15 |
| :---: | :---: | :---: | :---: |
| Out-of-sample valuations | Likely standard contracts | Eligible agents | Eligible agencies |

### Can certain representation portfolios outperform the market benchmark?

![Average annual salary differences for agents representing at least ten distinct players](figures/major_agent_salary_performance.png)

- **Aaron Mintz and Rich Paul** led the uncertainty-adjusted rankings among agents with at least ten distinct players. Their listed portfolios averaged approximately **$1.92 million** and **$1.15 million** above expected annual compensation, respectively.
- **Klutch Sports Group** led the uncertainty-adjusted rankings among larger agency portfolios, followed by Priority Sports & Entertainment.
- Several smaller portfolios produced substantially larger observed efficiency estimates, but their limited client samples make those estimates more uncertain.
- **No agent or agency achieved statistical significance after correcting for multiple comparisons.** The data reveal interesting descriptive patterns, not definitive evidence that particular representatives negotiate better contracts.

![Average annual salary differences for agencies representing at least ten distinct players](figures/major_agency_salary_performance.png)

The charts above show average annual dollar differences from the valuation model. These financial comparisons are distinct from the study's primary rankings, which account for differences in prediction uncertainty and portfolio reliability.

## Visualization gallery

The [complete figures directory](figures/) contains visualizations for both basketball fans and technical readers.

### The contracts behind the rankings

![Largest positive and negative differences between actual and model-estimated annual salaries](figures/biggest_contract_surprises.png)

These are the largest departures from the model's expectations, not necessarily the best or worst negotiations. A large residual may also reflect information the model could not observe.

Want to explore particular signings?

- [Expanded agent salary leaderboard](figures/expanded_agent_salary_leaderboard.png) — all eligible agents, with their average salary differences and largest positive and negative contract residuals.
- [Contract highlights: selected agents](figures/agent_contract_highlights.png) — the signings behind several prominent portfolios.
- [Contract highlights: additional agents](figures/additional_agent_contract_highlights.png) — a closer look beyond the largest portfolios.

### Individual agent portfolios

Each profile compares actual contract compensation with the corresponding expected salary, identifies departures in both directions, and summarizes the agent's listed portfolio.

| Featured agent | Distinct players | Contracts | Portfolio |
|---|---:|---:|---|
| Rich Paul | 25 | 38 | [View chart](figures/agent_profiles/rich_paul_portfolio.png) |
| Aaron Mintz | 20 | 31 | [View chart](figures/agent_profiles/aaron_mintz_portfolio.png) |
| Mark Bartelstein | 16 | 34 | [View chart](figures/agent_profiles/mark_bartelstein_portfolio.png) |
| Bill Duffy | 9 | 15 | [View chart](figures/agent_profiles/bill_duffy_portfolio.png) |
| Drew Morrison | 6 | 12 | [View chart](figures/agent_profiles/drew_morrison_portfolio.png) |
| Chafie Fields | 3 | 5 | [View chart](figures/agent_profiles/chafie_fields_portfolio.png) |
| Mike Lindeman | 5 | 12 | [View chart](figures/agent_profiles/mike_lindeman_portfolio.png) |
| Jeff Schwartz | 7 | 12 | [View chart](figures/agent_profiles/jeff_schwartz_portfolio.png) |

[Browse all individual agent profiles](figures/agent_profiles/)

Portfolio counts refer to the original study's primary analytical sample and reflect the final identity corrections.

### How reliable are the rankings?

![Observed agent efficiency estimates versus empirical Bayes estimates](figures/final_agent_shrinkage.png)

Empirical Bayes shrinkage pulls less reliable estimates toward the estimated population mean. It helps avoid overinterpreting extreme results from very small portfolios.

| Statistical analysis | Visualizations |
|---|---|
| Final uncertainty-adjusted estimates | [Agent forest plot](figures/final_agent_forest_plot.png) · [Agency forest plot](figures/final_agency_forest_plot.png) |
| Empirical Bayes shrinkage | [Agents](figures/final_agent_shrinkage.png) · [Agencies](figures/final_agency_shrinkage.png) |
| Alternative valuation benchmarks | [Agent model sensitivity](figures/agent_valuation_model_robustness.png) · [Agency model sensitivity](figures/agency_valuation_model_robustness.png) |
| Shared representation | [Co-agent attribution sensitivity](figures/coagent_attribution_sensitivity.png) |
| Residual diagnostics | [Residual adjustment distributions](figures/residual_adjustment_distributions.png) · [Year and salary-tier calibration](figures/year_tier_calibration.png) · [Contract structure audit](figures/contract_structure_residuals.png) |

For completeness, the gallery also includes intermediate diagnostics from before final representation corrections: bootstrap intervals ([agents](figures/agent_bootstrap_confidence_intervals.png) · [agencies](figures/agency_bootstrap_confidence_intervals.png)) and early shrinkage comparisons ([agents](figures/agent_shrinkage_comparison.png) · [agencies](figures/agency_shrinkage_comparison.png)). For reported rankings, use the charts and tables labeled **final**.

### Market structure and valuation

- [Agency market share](figures/agency_market_share.png) — the distribution of represented contracts across organizations.
- [Agent portfolio specialization](figures/agent_portfolio_specialization.png) — differences in the types of clients represented.
- [Final model feature importance](figures/final_feature_importance.png) — which inputs were important to the selected salary valuation model.

---

## Methodology

### 1. Build the contract valuation dataset

The pipeline combines historical NBA free-agent contracts, player and agency directories, salary-cap information, player demographics, regular-season and playoff statistics, and advanced impact metrics. Features summarize pre-signing performance, availability, career characteristics, draft history, and historical market conditions.

Compensation is modeled as a share of the salary cap rather than raw dollars to make outcomes more comparable across seasons.

### 2. Estimate expected market compensation

The study compares baseline models, regularized regression, random forests, gradient boosting, CatBoost, XGBoost, and model blends. Historical validation respects chronological ordering rather than randomly splitting contracts across years.

The selected benchmark is an expanding-window **XGBoost raw/log blend** using the core performance and market features, with a 50/50 combination of raw-target and log-target predictions. Prior compensation is evaluated as an alternative benchmark, rather than included in the selected model.

| Evaluation metric | 2021–2025 validation | 2026 holdout |
|---|---:|---:|
| Contracts | 618 | 132 |
| Mean absolute error (salary-cap percentage points) | 1.597 | 1.863 |
| Mean absolute error (annual dollars) | $2.09M | $3.07M |
| R² | 0.761 | 0.424 |
| Spearman rank correlation | 0.830 | 0.848 |

The holdout year was reserved from model selection. The weaker holdout R² and higher error are important indications that individual valuations remain imperfect, even when relative salary ordering is reasonably strong.

### 3. Measure contract performance

For each out-of-sample contract, the financial residual is:

**Actual average annual salary − model-estimated average annual salary**

A positive residual means a contract exceeded the benchmark; a negative residual means it fell below it.

Because prediction errors vary substantially across salary levels, residuals are also calibrated using historical errors within predicted salary tiers. They are centered, standardized, and clipped to limit the influence of extreme standardized residuals.

Twenty-one likely nonstandard contracts were excluded from the primary efficiency analysis using a contract-structure proxy, resulting in a sample of 729 contracts. Because this filter was developed after reviewing the holdout, filtered holdout findings are exploratory.

### 4. Evaluate agents and agencies

The primary ranking metric is an **empirical Bayes estimate of standardized contract efficiency**, rather than total contract value or average dollar residual.

- Minimum eligibility: **five contracts and three distinct players**.
- Larger-portfolio analysis: **ten or more distinct players**.
- Player-clustered bootstrap with **5,000 resamples**.
- Empirical Bayes shrinkage using estimated sampling variability.
- Two-sided player-clustered sign-flip tests: exact enumeration for small portfolios and **20,000 Monte Carlo iterations** for larger ones.
- Benjamini–Hochberg, Benjamini–Yekutieli, and Holm multiple-testing adjustments, including combined Holm correction across agents and agencies.

The analysis also checks sensitivity to player concentration, salary tiers, contract structure, temporal samples, alternative valuation models, and primary-only versus fractional co-agent attribution.

---

## Repository guide

The research is organized into five sequential Jupyter notebooks.

| Notebook | What it does |
|---|---|
| [01 — Data preparation](01_data_preparation.ipynb) | Cleans and consolidates contract and representation data, normalizes salaries, and identifies eligible free agents. |
| [02 — Player performance](02_player_performance.ipynb) | Collects historical NBA statistics, resolves player identities, and integrates advanced metrics. |
| [03 — Feature engineering](03_feature_engineering.ipynb) | Builds time-aware performance, career, availability, and market features. |
| [04 — Contract valuation](04_contract_valuation.ipynb) | Compares and tunes machine learning models, evaluates chronological validation and the 2026 holdout, and exports market valuations. |
| [05 — Agent efficiency](05_agent_efficiency.ipynb) | Analyzes financial residuals, estimates statistical uncertainty, tests robustness, and generates the final tables and visualizations. |

**Technology:** Python · pandas · NumPy · scikit-learn · XGBoost · CatBoost · SciPy · statsmodels · Matplotlib · seaborn · Jupyter

## Reproduce the analysis

Python 3.11 is recommended. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

1. Obtain authorized copies of the input data listed in [data/README.md](data/README.md).
2. Run Notebooks 01–05 sequentially, with the working directory set to the repository root.
3. Notebook 02 requires access to the statistics providers if local caches are unavailable.
4. Notebook 04 retains the historical model-screening and tuning workflow and may take substantial time.
5. Notebook 05 saves the final inference, financial metrics, leaderboards, and charts under `results/agent_analysis/`. The visualization export at the end can copy the saved PNGs into `figures/`.

Published numbers summarize the original study. Exact replication depends on retaining the original data snapshot and software environment; live data sources and representation directories may change.

### Data sources

- [Spotrac](https://www.spotrac.com/nba/) — premium contract, free-agency, extension, and agent-directory exports.
- [NBA Stats](https://www.nba.com/stats/) — player-season statistics and demographics, accessed via [nba_api](https://github.com/swar/nba_api).
- [Basketball Reference](https://www.basketball-reference.com/) — supplementary advanced metrics and award information.

Raw source data, cached pulls, fitted models, and generated contract-level datasets are excluded from the repository. Obtain the data through authorized access, and follow the applicable provider terms before redistributing any source material or derived figures.

## Limitations

- **Representation is not independently verified at signing.** Of the 729 contracts in the primary sample, 638 have listed agent representation and 499 have canonical agency representation. Directory information may differ from the representative who negotiated the original contract.
- **Contract valuation is not a causal counterfactual.** Players, agents, and teams are not randomly matched, and the model does not account for every relevant circumstance.
- **Salary is not the entire contract.** Guarantees, incentives, options, term length, playing opportunity, preferred destinations, injuries, and team financial constraints can affect decisions.
- **Small portfolios limit statistical power.** Repeated contracts are clustered by player; very few independent clients can still lead to imprecise inference.
- **Uncertainty estimates are conditional.** Bootstrap and empirical Bayes intervals do not propagate all valuation-model and calibration uncertainty.
- **Holdout filtering is exploratory.** The likely nonstandard contract proxy was introduced after inspecting the 2026 holdout; alternative-model comparisons cover historical contracts only.

The rankings are intended as **descriptive, uncertainty-adjusted indicators of historical contract outcomes**, not definitive assessments of individual negotiating ability. Failure to establish statistical significance is not proof that all agents perform identically.

---

## About the project

This independent research was developed by **Jacob Kauffman** to explore the intersection of basketball analytics, labor markets, machine learning, and statistical inference.

The objective is not to identify a universally “best” NBA agent, but to develop a transparent, reproducible framework for studying contract outcomes relative to observable market expectations.
