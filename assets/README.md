# Runtime assets

`assets/models/objective1/` contains the deployed Objective 1 weights and associated inference metadata. `assets/models/objective2/` contains Objective 2 TF-IDF, NB04, tokenizer, and preserved severity artifacts. Research-only outputs remain in `research/`. Required large files are tracked by Git LFS; collaborators need `git lfs pull` before application startup. Never put credentials or `.env` files here.
