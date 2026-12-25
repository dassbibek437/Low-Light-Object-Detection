# Results directory

No new experimental outputs were generated during the repository audit. In particular, there are no fabricated mAP, precision, recall, FPS, PSNR, SSIM, LPIPS, parameter-count, or FLOP results.

Existing historical artifacts are:

- `external/scores_visualization/data/tiny-data.csv`
- `external/scores_visualization/data/val_map_across_models.csv`
- `readme_imgs/img.png`
- `readme_imgs/img_1.png`

Future experiment outputs should be organized as follows, with a manifest beside every table/figure:

```text
results/
  metrics/                 # detection and enhancement metrics
  comparison_tables/       # controlled configuration comparisons
  enhancement_samples/     # original/enhanced/reference triplets when references exist
  detection_outputs/       # raw predictions and visualizations
  confusion_matrices/
  performance_analysis/    # latency, memory, parameters, MACs/FLOPs
  robustness_analysis/     # seeded degradation manifests and results
  ablation_studies/
  figures/
```

Each output must include the exact configuration, seed, data split/hash, checkpoint hash, dependency versions, hardware, and whether the value was measured or reported from an existing artifact.
