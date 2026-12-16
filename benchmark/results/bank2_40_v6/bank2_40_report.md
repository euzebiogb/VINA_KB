# Bank 2 Expanded Apo/Holo Cross-Docking (N = 40)

| Method | Top-1 <= 2A (95% CI) | Top-3 <= 2A (95% CI) | Top-9 <= 2A | Med RMSD | Clash <2A Top-1 / Top-3 | Med Time (ms) |
|---|---|---|---|---|---|---|
| `v0_holo` | 40.0% [25.0, 55.0] | 55.0% [40.0, 70.0] | 67.5% | 2.727 | 45.5% / 54.5% (n=11) | 5981 |
| `v0_cross` | 17.5% [7.5, 30.0] | 32.5% [20.0, 47.5] | 40.0% | 3.995 | 0.0% / 9.1% (n=11) | 5669 |
| `v4b_cross` | 20.0% [7.5, 32.5] | 27.5% [15.0, 42.5] | 37.5% | 4.365 | 0.0% / 0.0% (n=11) | 9500 |
| `v6_cross` | 20.0% [7.5, 32.5] | 35.0% [20.0, 50.0] | 45.0% | 5.133 | 0.0% / 0.0% (n=11) | 11855 |

## Paired Statistical Tests

| Comparison | Improved/Regressed (Top-1) | McNemar Top-1 p | McNemar Top-3 p | Wilcoxon RMSD p |
|---|---|---|---|---|
| `v4b_cross_vs_v0_cross` | +3 / -2 | 1 | 0.7539 | 0.7695 |
| `v6_cross_vs_v0_cross` | +3 / -2 | 1 | 1 | 0.8264 |
| `v6_cross_vs_v4b_cross` | +1 / -1 | 1 | - | 0.4049 |
