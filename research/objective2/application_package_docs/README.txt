OBJECTIVE 2 — NTSB AI INVESTIGATOR
Application package for implementation in VS Code.

CONTENTS
- app_artifacts/hazard_tfidf/: TF-IDF hazard model, vectorizer, vocabulary, and Mode B inference/extraction modules.
- app_artifacts/severity/: S1 structured severity model and preprocessing artifacts.
- data/: historical event, aircraft, narrative, chronology, evidence, and precomputed retrieval data.
- metrics/: validation and outcome-masked test evaluation artifacts.

MODES
Mode A: Historical event investigation using event data, hazard predictions, chronology, evidence, and available similar-case results.
Mode B: New narrative analysis using Groq extraction and TF-IDF hazard prediction.

IMPORTANT LIMITATIONS
- Similar-case retrieval is precomputed for 1,271 validation queries; it is not arbitrary live retrieval.
- Severity is an S1 structured-data model. It is not a validated narrative-only severity predictor.
- Severity has no independent test evaluation in this package.
- Mode B extraction depends on a Groq API key supplied through an environment variable. Never hardcode or package the key.
- Hazard predictions are model outputs, not confirmed causes.
- Investigation reports must distinguish source evidence, model predictions, and interpretation.
- The system is a research prototype, not an official NTSB investigation tool.
