# Future work and research assessment

## Highest-value next experiments

1. **Reproduce a raw detector baseline first.** Obtain the ExDark images and a specific checkpoint, pin the environment, and save raw predictions plus a run manifest. Do not start with a large enhancement sweep.
2. **Build a deterministic evaluation manifest.** Record image IDs/hashes, split, seed, preprocessing, degradation level, detector checkpoint, confidence/IoU settings, and dependency versions.
3. **Add a shared evaluator.** Export mAP50, mAP50:95, per-class AP, precision/recall/F1 at declared thresholds, PR curves, confusion matrices, and score distributions from the same predictions.
4. **Run controlled enhancement ablations.** Compare raw, fixed gamma, GLARE, and HVI-CIDNet on identical images and detector settings. Include latency and visual artifact analysis.
5. **Evaluate robustness offline.** Generate seeded noise/blur/resolution/compression variants and save the degradation parameters with each image.
6. **Test generalization.** Add a separately licensed low-light detection dataset and report domain shift rather than pooling incompatible labels silently.
7. **Profile computation.** Measure enhancement and detection separately on CPU/GPU with warm-up, batch size, precision, and memory reporting.

## Research questions worth addressing

- Does enhancement improve detection ranking, or merely change confidence scores?
- Which detector/enhancement combinations benefit from fine-tuning versus frozen backbones?
- Are gains consistent across illumination conditions and rare classes?
- Does enhancement introduce hallucinated objects or suppress small objects?
- Is the computational cost of GLARE/HVI justified by detection gains?
- Does a model trained on ExDark transfer to an unseen low-light domain?

## Novelty assessment

The inspected repository is primarily an **engineering benchmark and adaptation of existing detectors and enhancement methods**. It does not introduce a new detector or enhancement architecture. A future controlled study of enhancement-versus-fine-tuning trade-offs, calibrated confidence, and cross-dataset generalization could be scientifically useful, but the current checkout does not yet provide the controlled evidence needed to claim a research contribution.

## Readiness assessment

- **Undergraduate research portfolio:** potentially suitable after documenting limitations, adding reproducible commands, and showing at least one verified baseline experiment.
- **Master's application / research internship:** promising as a foundation, but reviewers will expect reproducible results, complete metrics, and error analysis.
- **Conference paper:** not ready; controlled experiments, statistical analysis, related-work positioning, and validated implementation are missing.
- **Journal submission:** not ready; the current evidence is insufficient for a novel methodological or empirical claim.

These are audit judgments, not predictions of acceptance.
