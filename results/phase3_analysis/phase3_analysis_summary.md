# Phase 3 Analysis Summary

## Scope

- Primary retrieval cutoff: Top-10.
- Total query × sigma rows: 3000.
- Clean Top-10 success cohort: 222 queries.
- Single-relevant clean-success cohort: 204 queries.
- Multi-relevant clean-success cohort: 18 queries.

## Main findings

1. **Small-noise calibration is strong.** At low sigma, the Top-k boundary approximation closely matches empirical failure.

2. **The boundary approximation becomes increasingly under-calibrated as noise grows.** This indicates that a single boundary competitor does not capture all multi-competitor effects in the higher-noise regime.

3. **Normalized margin remains useful for ranking query fragility.** The theory can remain strongly rank-correlated with empirical failure even when its absolute probabilities become poorly calibrated.

4. **Local competitor density helps explain theory error.** As sigma increases, queries with more irrelevant documents close to the relevant score tend to have larger empirical-minus-theoretical residuals.

5. **Multiple relevant documents create redundancy.** The single-best-relevant analytical model does not fully capture this effect, so single-relevant queries are the cleanest cohort for validating the theory.

## Automatically detected landmarks

- Mean empirical Top-10 failure among clean successes first reaches about 20% at σ ≈ 0.04.
- Largest mean calibration residual occurs at σ=0.05: empirical − theory = 0.2644.
- Strongest |Spearman| correlation between density_c2 and theory residual occurs at σ=0.05: ρ=0.9359.

## Recommended report figures

- `plots/phase3/system_hit_at_10_vs_sigma.png`
- `plots/phase3/system_ndcg_at_10_vs_sigma.png`
- `plots/phase3/theory_vs_empirical_mean.png`
- `plots/phase3/theory_error_vs_sigma.png`
- `plots/phase3/single_vs_multi_relevant_failure.png`
- Detailed theory-vs-empirical, residual-vs-density, and normalized-margin plots for representative sigma values.

## Important interpretation

The Phase 2 boundary probability is an analytical approximation, not the full Top-k failure probability. The Phase 3 empirical result is the ground-truth Monte Carlo estimate under the chosen noise model.