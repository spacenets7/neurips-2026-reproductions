# Follow-up campaign (2026-12-08)

Starting point: this repository @ `e3184d7bc6ad4ff7f92040a88640a810e7542040`. `python3 -B verify_review.py` passed before any
change ([_campaign/verify_review_before.txt](_campaign/verify_review_before.txt)) and after
([_campaign/verify_review_after.txt](_campaign/verify_review_after.txt)). Nothing outside `followup/` was modified.

All compute ran on one unpaid Lor sandbox: 2 vCPU (one physical core), 3 GB RAM. **Paid compute: $0. No paid or GPU run
was proposed or provisioned.** The platform could not isolate concurrent jobs, so CPU-heavy work was serialized through a
lock ([_campaign/heavy.sh](_campaign/heavy.sh), log in [_campaign/heavy_lock_log.txt](_campaign/heavy_lock_log.txt)). The
TreeWalker timing ran alone, in a QUIET window. Shared rules: [_campaign/RULES.md](_campaign/RULES.md). Each paper folder
has a PROTOCOL.md that was committed before its main results were computed. Those commits are in a private working
history that is not published here. [_campaign/PROTOCOL_FREEZES.md](_campaign/PROTOCOL_FREEZES.md) lists them with
their times and frozen-text hashes. Check the snapshot with `python3 -B followup/check_followup.py` (checksums and frozen
protocol prefixes; standard library only).

| Paper | Follow-up result | Effect on published verdict | Locked CPU |
|---|---|---|---|
| [GIST 2603.16849](2603.16849/README.md) Fig 3 | The released operator with released sparse projections converges to a law-dependent limit: cross weights 1/23 vs 5/16 for equal-Gram queries, vs 1/(π+1) for Gaussian. All exact and 40-seed checks pass. Assumption (f) of Corollary A.8 does not hold in general for that sparse law. No Figure 3 runner exists in any of the release's 11 commits. | **Unchanged: inconclusive.** The Cora replay is pending until the Figure 3 protocol is established. | 1 min |
| [TreeWalker 2610.03939](2610.03939/README.md) Table 10 | 5 rounds × 16 cells, oracle passed every time, sentinel ran. Speedups 1.31×–21.5×, ±≤1% across rounds. Rises with G for every k; declines with k for every G. | **Strengthened and corrected.** The k-decline holds at all G, not only G ≤ 16. The large published G = 64/128 magnitudes did not recur. | ~25 min |
| [R-MOGP 2510.26401](2510.26401/README.md) Table 2 | 190 fits, 0 exceptions. Mean outlier gaps of −2.09 and −2.07 RMSE, with R-MOGP winning 30/30 each. Clean gap −0.0006, 90% CI [−0.0083, +0.0071]: equivalent within the pre-set ±0.01. | **Outlier advantage confirmed.** Clean mean-gap equivalence holds within ±0.01 (one dataset, defaults). The 0–9 Table 2 numbers stay inconclusive. | ~2.1 h |
| [Spectral 2605.01136](2605.01136/README.md) Fig 2 | Parity on the 120 published pairs at rtol 1e-9. On fresh graphs the gap rises with target distortion in all 4 combinations; targets 0.18–0.36 collapse to about 0.39–0.40 achieved. 6/20 geometric graphs are disconnected (amendment, S1 supplement to 480 pairs). | **Qualitative verdict stands.** The trend is only resolved above about 0.45 achieved distortion and only on connected graphs. The geometric run also saturated at c = 8. | ~6 min |
| [Njord 2605.15470](2605.15470/README.md) Table 11 | The overlap-aware scorer matches saved checkpoints exactly in replay mode. Over all 52 inits: lead 1 RMSE 0.777 (CI 0.655–0.907), lead 3 0.832, against the published 0.470 / 0.519, which match the first initialization under the pinned selector. Matched GLO12 is worse by +0.016 / +0.031 °C. Descriptive post-hoc check excluding January: 0.836 / 0.870, GLO12 still worse by +0.015 / +0.019 °C. | **Published numbers reproduce, but leads 1 and 3 are not representative of the year.** Njord still beats GLO12 at those leads, by a smaller margin. | ~32 min |
