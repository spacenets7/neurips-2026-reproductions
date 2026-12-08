# rows=480 seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] dims=[64, 256, 1024]
## Conditions: mean ± sd (ddof=1) at r=256; OLS slope of log(mean) vs log r; per-seed slopes mean ± sd; pilot rule verdict
| pipeline | projection | estimator | scope | r=64 mean | r=256 mean ± sd | r=1024 mean | slope(log mean) | per-seed slope | verdict@256 |
|---|---|---|---|---|---|---|---|---|---|
| P0 | gaussian | relu | full (primary) | 31.33% | 15.46 ± 1.35% | 7.78% | -0.503 | -0.501 ± 0.047 | not near |
| P0 | gaussian | relu | lcc (diagnostic) | 19.71% | 10.08 ± 1.55% | 4.98% | -0.496 | -0.492 ± 0.090 | not near |
| P0 | gaussian | arccos | full | 20.80% | 10.32 ± 0.51% | 5.06% | -0.510 | -0.510 ± 0.034 | not near |
| P0 | gaussian | arccos | lcc (diagnostic) | 13.97% | 6.65 ± 0.54% | 3.42% | -0.507 | -0.508 ± 0.062 | not near |
| P0 | sparse | relu | full (primary) | 148.93% | 106.40 ± 4.83% | 86.39% | -0.196 | -0.195 ± 0.026 | not near |
| P0 | sparse | relu | lcc (diagnostic) | 30.65% | 19.43 ± 1.78% | 15.75% | -0.240 | -0.239 ± 0.068 | not near |
| P0 | sparse | arccos | full | 38.92% | 17.69 ± 1.11% | 8.71% | -0.540 | -0.539 ± 0.058 | not near |
| P0 | sparse | arccos | lcc (diagnostic) | 15.97% | 8.98 ± 1.29% | 5.16% | -0.407 | -0.410 ± 0.104 | not near |
| REPO | gaussian | relu | full | 27.56% | 14.22 ± 0.62% | 7.03% | -0.493 | -0.493 ± 0.022 | not near |
| REPO | gaussian | relu | lcc (diagnostic) | 27.29% | 14.09 ± 0.65% | 6.98% | -0.492 | -0.492 ± 0.023 | not near |
| REPO | gaussian | arccos | full | 17.31% | 8.68 ± 0.25% | 4.30% | -0.503 | -0.503 ± 0.012 | not near |
| REPO | gaussian | arccos | lcc (diagnostic) | 17.14% | 8.61 ± 0.27% | 4.26% | -0.502 | -0.502 ± 0.013 | not near |
| REPO | sparse | relu | full | 52.32% | 32.14 ± 0.69% | 24.41% | -0.275 | -0.275 ± 0.012 | not near |
| REPO | sparse | relu | lcc (diagnostic) | 45.67% | 27.86 ± 0.73% | 21.10% | -0.279 | -0.278 ± 0.015 | not near |
| REPO | sparse | arccos | full | 17.59% | 8.70 ± 0.15% | 4.41% | -0.499 | -0.499 ± 0.012 | not near |
| REPO | sparse | arccos | lcc (diagnostic) | 17.41% | 8.63 ± 0.16% | 4.37% | -0.498 | -0.498 ± 0.014 | not near |

## Paired differences at r=256 (percentage points; mean ± sd over seeds), one factor changed
| factor | held fixed | difference |
|---|---|---|
| estimator: arccos − relu | P0, gaussian, full | -5.14 ± 0.98 |
| estimator: arccos − relu | P0, gaussian, lcc | -3.44 ± 1.54 |
| estimator: arccos − relu | P0, sparse, full | -88.71 ± 5.39 |
| estimator: arccos − relu | P0, sparse, lcc | -10.45 ± 1.99 |
| estimator: arccos − relu | REPO, gaussian, full | -5.54 ± 0.50 |
| estimator: arccos − relu | REPO, gaussian, lcc | -5.49 ± 0.51 |
| estimator: arccos − relu | REPO, sparse, full | -23.44 ± 0.77 |
| estimator: arccos − relu | REPO, sparse, lcc | -19.23 ± 0.81 |
| preprocessing: REPO − P0 | gaussian, relu, full | -1.24 ± 1.25 |
| preprocessing: REPO − P0 | gaussian, relu, lcc | +4.01 ± 1.52 |
| preprocessing: REPO − P0 | gaussian, arccos, full | -1.63 ± 0.50 |
| preprocessing: REPO − P0 | gaussian, arccos, lcc | +1.96 ± 0.71 |
| preprocessing: REPO − P0 | sparse, relu, full | -74.26 ± 5.13 |
| preprocessing: REPO − P0 | sparse, relu, lcc | +8.43 ± 2.01 |
| preprocessing: REPO − P0 | sparse, arccos, full | -8.99 ± 1.12 |
| preprocessing: REPO − P0 | sparse, arccos, lcc | -0.35 ± 1.32 |
| scope: lcc − full | P0, gaussian, relu | -5.38 ± 0.98 |
| scope: lcc − full | P0, gaussian, arccos | -3.67 ± 0.70 |
| scope: lcc − full | P0, sparse, relu | -86.97 ± 4.86 |
| scope: lcc − full | P0, sparse, arccos | -8.71 ± 0.93 |
| scope: lcc − full | REPO, gaussian, relu | -0.13 ± 0.04 |
| scope: lcc − full | REPO, gaussian, arccos | -0.08 ± 0.03 |
| scope: lcc − full | REPO, sparse, relu | -4.28 ± 0.34 |
| scope: lcc − full | REPO, sparse, arccos | -0.08 ± 0.02 |
