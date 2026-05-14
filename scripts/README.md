# Scripts

This folder contains public-release copies of representative scripts used in the released workflow.

1. Downstream analysis scripts
   - BM25 baseline
   - threshold sweep / WSS operating points
   - bootstrap CI
   - shuffle-label control
   - attribution summaries

2. Figure and table generation scripts
   - figure generation
   - public-safe tables

3. Optional feature-extraction script for conditional end-to-end reruns
   - `scripts/feature_extraction/extract_hidden_states.py`
   - requires original source datasets, model access, and suitable compute environment
   - users must adapt config paths and dataset column names

These materials support a public-safe reproducibility package. They are not presented as a guaranteed one-click, fully self-contained reproduction environment.
