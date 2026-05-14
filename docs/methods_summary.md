# Methods Summary

The full workflow combined review-specific prompt templates with Meta-Llama-3.1-8B-Instruct hidden-state extraction, followed by logistic-regression probes trained on hidden-state representations. Operating points were evaluated by threshold sweeps, with WSS-focused summaries reported at high-recall targets.

The repository also documents a BM25 lexical baseline, bootstrap confidence-interval estimation for AUROC, AP, and WSS metrics, shuffle-label negative controls, and hidden-state separability diagnostics including centroid-based summaries and two-dimensional PCA visualization summaries. A hidden-state extraction script is included as a public-safe reference implementation for conditional end-to-end reruns; users must adapt dataset columns, local paths, and model access settings to their own environment.

The main workflow reflected in the public configuration template uses `max_length=4096`, extracts the final-layer hidden state at the last token position, and assumes a suitable GPU or compute environment for feature extraction. Because source title-and-abstract records, model weights, and large hidden-state feature matrices are not redistributed, the repository is designed as a public-safe reproducibility package rather than a self-contained raw-data release.
