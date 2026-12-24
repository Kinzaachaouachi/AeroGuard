# AeroGuard Sustainability - SO5B Climate Copilot V1

## Features

- 12 local scientific tools.
- 2450 indexed scientific knowledge chunks.
- Multilingual E5 dense retrieval.
- BM25, hybrid and enhanced retrieval.
- GroqCloud GPT-OSS-20B integration.
- Multi-step agentic orchestration.
- Bounded conversational memory.
- Citation identifier validation.
- Scientific reports in HTML, Markdown and JSON.

## Installation

Use a compatible Python environment:

    pip install -r requirements_copilot.txt

## GroqCloud configuration

Supply GROQ_API_KEY through an environment variable
or a secure secret manager.

Linux:

    export GROQ_API_KEY="YOUR_KEY"

Windows PowerShell:

    $env:GROQ_API_KEY="YOUR_KEY"

Never commit or distribute the real API key.

## Interactive question

    python copilot.py "Calculate CO2 for 1000 kg of Jet A-1."

## Generate a report

    python copilot.py "Calculate CO2 for 1000 kg of Jet A-1." --report DEMO_001

## Python integration

    from copilot import climate_copilot
    result = climate_copilot("Explain persistent contrails.")

## Direct local scientific tools

    from tool_engine import execute_scientific_tool
    result = execute_scientific_tool(
        "calculate_jet_co2",
        {"fuel_kg": 1000}
    )

All 12 scientific tools can be called locally.

## Privacy

The remote agent exposes only two tools by default:
external scientific retrieval and generic Jet A-1
combustion calculations.

Do not submit confidential data in questions.
Keep the complete archive private unless sharing
its embedded data and documents is authorized.

## Scientific validation

- 48 reproduced retrieval rankings in B6.
- 30/30 functional checks in the final B9 run.
- Scientific results and original evidence preserved.
- Standalone orchestration tested using a mocked LLM.

The functional pass rate is not a general LLM accuracy.

## Limitations

- Live LLM inference requires Internet and a Groq API key.
- Only two tools have been evaluated through the live agent.
- Citation semantic entailment is not formally verified.
- Full prompt injection resistance is not established.
- Reports are exploratory scientific decision support.
- The package is not certified for operational aviation.
- Cross-platform compatibility is not established.