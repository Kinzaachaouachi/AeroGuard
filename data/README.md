# Application data

`data/objective2/` contains the supplied historical accident records, narratives, aircraft records, chronology, evidence/retrieval inputs, and evaluation metrics used by the Objective 2 service. Do not overwrite or regenerate these source datasets as part of normal application operation. Research-derived training matrices and outputs belong in `research/objective2/experiments/` unless the live inference service consumes them, in which case document that runtime dependency and place the canonical copy under `assets/models/objective2/`.
