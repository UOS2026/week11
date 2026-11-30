# WikiArt Week 11 · Validation V3

[Executed notebook](AILAB_w11_Validation_V3.ipynb)

One shared configuration was used for seeds 42–46. Scores are balanced accuracy on the assignment's Validation splits.

| Seed | Previous (%) | V3 (%) | Gain (pp) |
|---|---:|---:|---:|
| 42 | 67.41 | 68.27 | +0.85 |
| 43 | 69.49 | 70.63 | +1.14 |
| 44 | 67.17 | 67.54 | +0.37 |
| 45 | 70.35 | 70.62 | +0.27 |
| 46 | 69.69 | 70.37 | +0.68 |
| Mean | 68.82 | **69.48** | **+0.66** |

Gains use unrounded scores. V3 aggregates evidence from an artist's other paintings and adjusts scores using frozen CLIP artist and style text evidence. This follow-up evaluates Validation only.
