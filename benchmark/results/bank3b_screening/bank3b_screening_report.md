# Bank 3B ChEMBL Low-Homology Virtual Screening (6 Targets, N=1140 Experimental Ligands)

Note: Experimental bioactivity data sourced from ChEMBL (`https://chembl.gitbook.io/chembl-interface-documentation/about`).

| Method | Mean AUROC | BEDROC (a=20) | BEDROC (a=80.5) | EF 1% | EF 5% | EF 10% | LogAUC | Med Time (ms) |
|---|---|---|---|---|---|---|---|---|
| `v0_screen` | 0.7173 | 0.3730 | 0.3404 | 2.64 | 2.53 | 2.44 | 0.2974 | 9368 |
| `v4_s1_screen` | 0.7187 | 0.4348 | 0.4545 | 4.22 | 3.06 | 2.56 | 0.3200 | 7566 |
| `v6a_screen` | 0.7133 | 0.4081 | 0.3995 | 2.64 | 2.85 | 2.56 | 0.3065 | 9525 |

## Per-Target AUROC & BEDROC20

| Target | SeqID% | N (Act/Inact) | V0 AUROC / B20 | V4-S1 AUROC / B20 | V6a AUROC / B20 |
|---|---|---|---|---|---|
| BCL2 | 21.74% | 30/160 | 0.719 / 0.555 | 0.628 / 0.500 | 0.634 / 0.508 |
| CTSK | 26.98% | 30/160 | 0.441 / 0.116 | 0.456 / 0.162 | 0.464 / 0.163 |
| PDE4B | 28.18% | 30/160 | 0.890 / 0.779 | 0.898 / 0.801 | 0.903 / 0.792 |
| PIM1 | 29.95% | 30/160 | 0.803 / 0.346 | 0.801 / 0.352 | 0.787 / 0.336 |
| AURKA | 31.6% | 30/160 | 0.744 / 0.279 | 0.788 / 0.476 | 0.758 / 0.390 |
| GSK3B | 32.79% | 30/160 | 0.707 / 0.163 | 0.742 / 0.318 | 0.734 / 0.258 |
