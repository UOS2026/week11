# Week 11 - CLIP Style Refinement

Training-free refinement of frozen CLIP ViT-B/32 predictions for 20,449 WikiArt paintings across 15 styles. Results use the five fixed artist-disjoint splits (seeds 42–46) and balanced accuracy, the mean per-style recall.

## Results

| Method | Mean Validation bAcc | Mean Test bAcc | Test SD |
| --- | ---: | ---: | ---: |
| Vanilla CLIP | 43.12% | 46.90% | 0.25 pp |
| CGPR | 43.42% | 47.38% | 0.38 pp |
| Final v13 selection | **65.57%** | **66.54%** | 1.31 pp |

The final selection improved Test balanced accuracy by **19.16 percentage points** on average over the stronger baseline for each seed. The original Test cell ran once after the per-seed configurations were frozen on Validation.

## Validation search

The table summarizes 4,845 seed-configuration evaluations. Each row shows the mean of the selected Validation scores for its five seeds.

| Version | Approach | Seed-config evaluations | Selected mean bAcc |
| --- | --- | ---: | ---: |
| v1 | Artist pooling, prior calibration, graph restart and artist-diverse pseudo-prototypes | 935 | 58.93% |
| v2 | Within-artist graphs, shared-covariance pseudo-label discriminants and concept contrasts | 665 | 61.80% |
| v3 | New CLIP descriptions and artist mentions from the supplied concept dictionary | 665 | 62.38% |
| v4 | Between-artist graph and independent CLIP artist metadata embeddings | 350 | 62.97% |
| v5 | Robust voting, equal-artist marginals, quantile calibration and pseudo-evidence | 395 | 63.77% |
| v6 | Visual artist-reference prompts with image-to-text similarity | 365 | 64.05% |
| v7 | Ensembles of complementary refiners selected on Validation | 260 | 64.33% |
| v8 | Reliability-weighted, robust and percentile-rank ensembles | 440 | 64.73% |
| v9 | Soft pseudo-label refinement with multiple visual prototypes per style | 125 | 64.74% |
| v10 | Painting-title text evidence, excluding the style directory | 125 | 64.85% |
| v11 | Artist-caption retrieval in the frozen CLIP text space | 210 | 65.25% |
| v12 | Cross-modal ensembles of artist-caption, title and visual refiners | 185 | 65.37% |
| v13 | Decorrelated style axes from variation among concept phrases | 125 | 65.57% |

## Saved outputs

- [Executed final notebook](AILAB_w11_vfinal.ipynb)
- [Final per-seed comparison](results/clip_refinement_w11/test_comparison.csv)
- [Results Report](results/clip_refinement_w11/results_report.md)
- [Validation trials and final configurations](results/)
- [Notebook source and experiment scripts](scripts/)

The final notebook embeds the selected CLIP text features. It uses the course data loader and the threadpoolctl package. The MyUBAI run used NumPy 1.26.4 and SciPy 1.15.3 in a single-thread numerical environment.
