# Tunable High-Recall Screening for Systematic Reviews Using Meta-Llama-3.1-8B-Instruct Hidden-State Logistic Probes

## Overview
This repository is a public-safe reproducibility package. It provides analysis scripts, public-safe aggregate outputs, prompt documentation, figures, metric definitions, and workflow documentation. It is not a self-contained raw-data release because original title-and-abstract records, model weights, and large hidden-state feature matrices are not redistributed.

## Repository contents
- `docs/` contains study-level documentation, data-source notes, methods summaries, metric definitions, prompt provenance, and reuse limitations.
- `scripts/` contains downstream analysis scripts, figure-generation utilities, and an optional feature-extraction reference implementation.
- `tables/` contains aggregate manuscript tables and cleaned public-safe supplementary tables.
- `figures/` contains the main and supplementary figure files used in the manuscript.
- `supplementary_data/` contains the criteria-prompt supplementary workbook and prompt template text files prepared for public release.

## What is included
- analysis scripts
- aggregate result tables
- cleaned public-safe supplementary tables
- criteria prompt table
- prompt template text files
- optional feature-extraction reference implementation
- figure files
- reproducibility documentation

## What is not included
- original title/abstract datasets are not redistributed
- model weights are not redistributed
- large hidden-state `.npy` feature matrices are not included
- record-level files containing titles or abstracts are not included
- users should obtain source datasets from Campos et al. 2024 and Chan et al. 2024/2025 original sources

## Data sources
- Anmarkrud_2022 and Theobald_2021 are derived from the educational systematic-review screening collections described by Campos et al. 2024.
- Chan_CD011218 is derived from the Mendeley Data release by Chan, He, Leung, and Verspoor 2024 and the associated dataset paper by Chan et al. 2025.
- Chan Mendeley Data DOI: 10.17632/7sgmg89zb6.1
- Campos paper DOI: 10.1007/s10648-024-09862-5

## Reproducibility scope
Reproducibility is supported at three levels:

1. Direct reproduction of public-safe downstream analyses:
   Users can inspect aggregate result tables, prompt documentation, metric definitions, figures, and analysis scripts.
2. Conditional rerun of downstream analyses:
   Users who provide compatible prediction-score files or hidden-state feature matrices can rerun threshold sweeps, bootstrap confidence intervals, shuffle-label controls, attribution summaries, and figure generation.
3. Conditional end-to-end rerun:
   Users who independently obtain the original source datasets, configure access to Meta-Llama-3.1-8B-Instruct, and use a suitable compute environment can rerun the hidden-state extraction workflow and downstream analyses. The public package has not been independently validated as a one-command, self-contained reproduction environment.

End-to-end reruns are possible for users who obtain the original source datasets, configure access to Meta-Llama-3.1-8B-Instruct, and run the feature-extraction workflow in a suitable compute environment. Because the source title-and-abstract records and large hidden-state feature matrices are not redistributed in this public repository, the repository is designed as a public-safe reproducibility package for downstream analyses, aggregate results, prompt documentation, and figure generation rather than as a self-contained raw-data release.

## Model access
Model weights are not redistributed in this repository. Users must obtain access to Meta-Llama-3.1-8B-Instruct through the appropriate model provider and comply with the applicable model license.

## Compute requirements
Feature extraction for 4096-token LLM inputs requires a suitable GPU or compute environment. Downstream analysis scripts are hardware-independent once compatible prediction scores or hidden-state features are available.

## Additional materials
Additional implementation details or compatible intermediate files may be requested from the author, subject to storage constraints and source-data licensing restrictions.

## Requirements
Core downstream-analysis dependencies include `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `openpyxl`, `rank-bm25`, and `scipy`. Optional feature-extraction dependencies include `torch`, `transformers`, `accelerate`, `tqdm`, and `pyyaml`.

## Citation
If you use this repository, please cite the associated manuscript and this repository DOI.

[Zenodo DOI to be added after release]

## License
Code is released under the MIT License. Non-code documentation, figures, and public-safe derived tables are released under CC BY 4.0 unless otherwise noted. Original source datasets and model weights are not redistributed and remain subject to their original licenses and terms.

## Contact
Yongzhang Ji  
Faculty of Psychology, Southwest University, Chongqing, China  
Email: royceji0605@email.swu.edu.cn
