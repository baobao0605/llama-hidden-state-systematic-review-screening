# Study Overview

This study evaluates whether hidden-state logistic probes built on Meta-Llama-3.1-8B-Instruct can support tunable, high-recall screening for systematic reviews. The released materials form a public-safe reproducibility package covering three benchmark screening datasets, comparing the hidden-state approach against BM25, and documenting operating-point behavior, bootstrap uncertainty, label-shuffle controls, and separability diagnostics.

The main reported pattern is that the hidden-state probe achieves much higher WSS@95 than the lexical BM25 baseline across the focal datasets, while the supporting supplementary materials document uncertainty intervals, score separation, and ceiling-style analyses.

Reproducibility is supported at multiple levels: direct inspection of public-safe downstream materials, conditional downstream reruns using compatible prediction-score files or hidden-state feature matrices, and conditional end-to-end reruns for users who independently obtain source datasets, configure model access, and run the workflow in a suitable GPU or compute environment.
