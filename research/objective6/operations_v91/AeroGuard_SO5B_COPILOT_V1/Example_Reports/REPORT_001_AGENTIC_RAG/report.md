# Persistent Contrails and Combustion CO2

**Report ID:** REPORT_001_AGENTIC_RAG

**Generated:** 2026-12-08T18:52:51.222696+00:00

## 1. Scientific objective

Explique les deux conditions nécessaires à la formation de traînées de condensation persistantes, en consultant la documentation externe Pycontrails dans AeroGuard. Ensuite, utilise l'outil de calcul des émissions pour déterminer le CO2 de combustion de 1000 kg de Jet A-1. Cite les documents et le résultat du calcul.

## 2. Results and interpretation

Les traînées de condensation persistantes se forment uniquement lorsque deux critères météorologiques sont simultanément remplis :

1. **Critère de Schmidt‑Appleman (SAC)** – la température et l’humidité de l’air doivent être telles que la condensation d’eau sur les particules de glace se produit rapidement, créant un nuage de glace stable.  
2. **Région d’« Ice Super‑Saturation » (ISSR)** – l’air doit être super‑saturé en vapeur d’eau, c’est‑à‑dire que la saturation relative dépasse 100 % pour la glace, ce qui permet la croissance des cristaux de glace dans le nuage.  

La combinaison de ces deux conditions (SAC ∩ ISSR) détermine les zones où les traînées restent persistantes [C:EXTDOC_000717_CH0001].

---

**Émission de CO₂ de combustion pour 1000 kg de Jet A‑1**

\[
\text{CO₂} = 1000 \text{ kg} \times 3{,}16 \frac{\text{kg CO₂}}{\text{kg carburant}} = 3160 \text{ kg CO₂}
\]

Cette valeur représente uniquement les émissions de CO₂ de combustion, sans tenir compte des émissions à effet de serre totales [T2].

## 3. Scientific methods and evidence

### T1 — search_scientific_knowledge

Execution successful: True

```json

{
  "success": true,
  "tool": "search_scientific_knowledge",
  "source": "SO5-B / B3-B5",
  "input_arguments": {
    "knowledge_origin": "EXTERNAL",
    "method": "dense",
    "module": "PYCONTRAILS",
    "query": "Pycontrails persistent contrail conditions",
    "top_k": 2
  },
  "result": {
    "success": true,
    "query": "Pycontrails persistent contrail conditions",
    "retrieval_method": "dense",
    "retrieved_chunks": 2,
    "passages": [
      {
        "chunk_id": "EXTDOC_000717_CH0009",
        "document_id": "EXTDOC_000717",
        "module": "PYCONTRAILS",
        "knowledge_origin": "EXTERNAL",
        "title": "pycontrails.models.pcr - pycontrails v0.66.1",
        "source_file": "REF_PYCONTRAILS.html",
        "source_locator": "Official webpage content",
        "page_number": null,
        "text": "source\n=\nTrue\n,\ninterpolation_method\n=\n'linear'\n,\ninterpolation_bounds_error\n=\nFalse\n,\ninterpolation_fill_value\n=\nnan\n,\ninterpolation_localize\n=\nFalse\n,\ninterpolation_use_indices\n=\nFalse\n,\ninterpolation_q_method\n=\nNone\n,\nverify_met\n=\nTrue\n,\ndownselect_met\n=\nTrue\n,\nmet_longitude_buffer\n=\n(0.0\n,\n0.0)\n,\nmet_latitude_buffer\n=\n(0.0\n,\n0.0)\n,\nmet_level_buffer\n=\n(0.0\n,\n0.0)\n,\nmet_time_buffer\n=\n(np.timedelta64(0\n,\n'h')\n,\nnp.timedelta64(0\n,\n'h'))\n,\nrhi_threshold\n=\n1.0\n,\nhumidity_scaling\n=\nNone\n,\nengine_efficiency\n=\n0.3\n,\nfuel\n=\n<factory>\n)\n¶\nBases:\nSACParams\n,\nISSRParams\nPersistent Contrail Regions (PCR) parameters.\nas_dict\n(\n)\n¶\nConvert object to dictionary.\nWe use this method instead of\ndataclasses.asdict\nto use a shallow/unrecursive copy.\nThis will return values as Any instead of dict.\nReturns\n:\ndict[str\n,\nAny]\n– Dictionary version of self.\ncopy_source\n=\nTrue\n¶\nCopy input\nsource\ndata on eval\ndownselect_met\n=\nTrue\n¶\nDownselect input\nMetDataset\nto region around\nsource\n.\nengine_efficiency\n=\n0.3\n¶\nJet engine efficiency, [\n\\(0 - 1\\)\n]\nfuel\n¶\nFuel type.\nOverridden by Fuel provided on input\nsource\nattributes\nhumidity_scaling\n=\nNone\n¶\nHumidity scaling\ninterpolation_bounds_error\n=\nFalse\n¶\nIf",
        "rank": 1,
        "dense_score": 0.8435430526733398,
        "bm25_score": null,
        "rrf_score": null,
        "citation_id": "C:EXTDOC_000717_CH0009"
      },
      {
        "chunk_id": "EXTDOC_000717_CH0001",
        "document_id": "EXTDOC_000717",
        "module": "PYCONTRAILS",
        "knowledge_origin": "EXTERNAL",
        "title": "pycontrails.models.pcr - pycontrails v0.66.1",
        "source_file": "REF_PYCONTRAILS.html",
        "source_locator": "Official webpage content",
        "page_number": null,
        "text": "pycontrails.models.pcr\n¶\nPersistent contrail regions (PCR = SAC & ISSR).\nEquivalent to (SAC & ISSR)\nFunctions\npcr\n(air_temperature, specific_humidity, ...)\nCalculate regions of persistent contrail formation.\nClasses\nPCR\n([met, params])\nDetermine points with likely persistent contrails (PCR).\nPCRParams\n([copy_source, ...])\nPersistent Contrail Regions (PCR) parameters.\nclass\npycontrails.models.pcr.\nPCR\n(\nmet\n=\nNone\n,\nparams\n=\nNone\n,\n**\nparams_kwargs\n)\n¶\nBases:\nModel\nDetermine points with likely persistent contrails (PCR).\nIntersection of Ice Super Saturated Regions (ISSR) with regions in which the Schmidt-Appleman\nCriteria (SAC) is satisfied.\nParameters\n:\nmet\n(\nMetDataset\n) – Dataset containing “air_temperature”, “specific_humidity” variables\nparams\n(\ndict[str\n,\nAny]\n,\noptional\n) – Override PCR model parameters with dictionary.\nSee\nPCRParams\nfor model parameters.\n**params_kwargs\n– Override PCR model parameters with keyword arguments.\nSee\nPCRParams\nfor model parameters.\ndefault_params\n¶\nalias of\nPCRParams\ndownselect_met\n(\n)\n¶\nDownselect\nmet\ndomain to the max/min bounds of\nsource\n.\nOverride this method if special handling is needed in met down-selection.\nsource\nmust be defined before",
        "rank": 2,
        "dense_score": 0.8414709568023682,
        "bm25_score": null,
        "rrf_score": null,
        "citation_id": "C:EXTDOC_000717_CH0001"
      }
    ],
    "retrieval_scores_are_probabilities": false,
    "relevance_guaranteed": false,
    "selection_provisional": true
  },
  "limitations": [
    "Retriever selection is provisional.",
    "Retrieved passages may be incomplete.",
    "Scores are not calibrated probabilities."
  ],
  "evidence_id": "T1"
}

```

### T2 — calculate_jet_co2

Execution successful: True

```json

{
  "success": true,
  "tool": "calculate_jet_co2",
  "source": "SO3 / SO5-A combustion CO2 factor",
  "input_arguments": {
    "fuel_kg": 1000
  },
  "result": {
    "success": true,
    "fuel_type": "JET_A1",
    "fuel_kg": 1000,
    "emission_factor_kg_co2_per_kg_fuel": 3.16,
    "combustion_co2_kg": 3160.0,
    "calculation": "fuel_kg * emission_factor",
    "lifecycle_emissions_included": false,
    "non_co2_effects_included": false,
    "direct_emissions_measurement": false
  },
  "limitations": [
    "Combustion CO2 only.",
    "Not lifecycle CO2 equivalent.",
    "Not a complete climate impact assessment."
  ],
  "evidence_id": "T2"
}

```

## 4. Scientific references

- [T1] SO5-B / B3-B5 —  

- [C:EXTDOC_000717_CH0009] pycontrails.models.pcr - pycontrails v0.66.1 — REF_PYCONTRAILS.html Official webpage content

- [C:EXTDOC_000717_CH0001] pycontrails.models.pcr - pycontrails v0.66.1 — REF_PYCONTRAILS.html Official webpage content

- [T2] SO3 / SO5-A combustion CO2 factor —  

## 5. Scientific limitations

- Modeled results are not direct measurements.

- Operational flight feasibility is not established.

- Citation identifiers do not guarantee scientific entailment.

- The report is exploratory and requires scientific review.

- Combustion CO2 and lifecycle CO2e are distinct quantities.

- Retriever selection is provisional.

- Retrieved passages may be incomplete.

- Scores are not calibrated probabilities.

- Combustion CO2 only.

- Not lifecycle CO2 equivalent.

- Not a complete climate impact assessment.

## 6. Execution and reproducibility audit

```json

{
  "status": "ANSWER_GENERATED",
  "provider": "GroqCloud",
  "model": "openai/gpt-oss-20b",
  "tool_calls": 2,
  "successful_tool_calls": 2,
  "api_calls": 3,
  "total_tokens": 5816,
  "latency_seconds": 2.3526373429999694,
  "citation_identifier_validation": true,
  "formal_answer_accuracy_verified": false,
  "citation_entailment_verified": false
}

```