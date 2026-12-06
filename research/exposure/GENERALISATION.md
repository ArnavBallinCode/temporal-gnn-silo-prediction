# Does the paper's forecasting result hold on a second email archive?

We reran `src/training/revision2_experiments.py` unchanged on email-Eu (Cornell archive, SNAP source), the first 18 contiguous 30-day windows (232,976 emails; the archive has an eight-month gap and a 1,784-email stub afterward, dropped). Timestamps were multiplied by 1000 to match the Enron millisecond format. Rolling origin starts at snapshot 8 (Enron: 16), giving 9 origins and 104 surviving cliques (Enron: 24 and 237), 3 seeds. Run with:

    TGNN_DATA_DIR=<dir> TGNN_OUT_DIR=outputs/revision2_eu TGNN_MIN_ORIGIN=8 python3 src/training/revision2_experiments.py --quick

MSE ratio to persistence, Protocol B (cliques that survive), 95% block-bootstrap interval:

| Model | Enron | Eu |
|---|---|---|
| Residual MLP | 0.96 [0.93, 1.00] | 0.93 [0.75, 1.01] |
| Residual GCN | 1.00 [0.97, 1.03] | 1.02 [0.92, 1.12] |
| Residual GraphSAGE | 1.00 [0.96, 1.03] | 1.08 [0.86, 1.20] |
| Residual GCN+GRU | 1.02 [0.98, 1.04] | 1.05 [1.02, 1.08] |
| Ridge AR | 0.95 [0.87, 1.07] | 0.75 [0.65, 0.90] |

Protocol A, persistence × hazard survival: 0.83 on Enron, 0.92 [0.84, 1.00] on Eu. No Holm-adjusted test is significant on either dataset. Survival AUROC: hazard model 0.65 (Enron) and 0.73 (Eu); neural survival heads 0.48-0.68.

**Reading.** The central conclusion generalises: graph and recurrent encoders do not beat persistence on Eu, and the residual GCN+GRU is slightly worse. The survival gain from a simple hazard model is smaller (8% vs 17%). Eu differs in one respect: simple linear recalibration and ridge AR improve on persistence by about 25%, more than on Enron, but with Holm p = .12 and nine origins this is suggestive only. Eu has fewer origins and one institution, so intervals are wide.

## DBLP coauthorship (negative result: the paper's setup does not transfer)

Same code, DBLP papers with at least three authors from 1975-1998 (129,173 papers), one 365-day window per year (24 snapshots), rolling origin from snapshot 10 (11 origins), 3 seeds. Run with `TGNN_DATA_DIR=<dir> TGNN_WINDOW_DAYS=365 TGNN_MIN_ORIGIN=10 TGNN_OUT_DIR=outputs/revision2_dblp python3 src/training/revision2_experiments.py --quick`. The run stopped at the last (Louvain) sweep because no origin had a surviving group; results through the clique-percolation sweep are saved in `outputs/revision2_dblp/results.json`. Pairs were dropped when building the input, so coauthor pairs cannot close triangles.

- **Groups almost never persist.** Only 3.3% of retained cliques have a Jaccard match in the next year (Enron: 40%); 5.2% under the pooled rule, 0.1% for Louvain. Only 17 surviving-group observations exist across 11 origins, so Protocol B (survivors only) cannot support any conclusion.
- **Retained cliques are large collaborations** (mean 11 authors; community methods 18-79), not small teams.
- **Protocol A** (all groups, dissolved scored as zero): every model is within a few percent of persistence (ratios 0.99-1.05), with an error of about 0.01 because nearly all targets are zero. Nothing beats the naive forecast, and nothing can, because there is almost nothing to forecast.

**Reading.** The forecasting question "will this clique's tension stay the same next period?" assumes recurring small groups, which email has and yearly publication data does not. DBLP does not confirm or contradict the Enron/Eu conclusion. It shows the method's scope: it applies to communication streams with persistent groups. A fair DBLP test would need a different group definition and a shorter window, which is a separate study.
