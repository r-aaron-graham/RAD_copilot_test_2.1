# RadCopilot Local

A local Python prototype for report drafting and text evaluation. The [offline demo](#reviewer-demo) tests the browser assets and Ollama adapter using a fixture. The [benchmark](radcopilot/benchmark/scorer.py) records how many inputs actually received a prediction. Use synthetic data only. Clinical performance has not been established.

[HTTP test](tests/test_reviewer_demo.py) · [Scoring tests](tests/test_benchmark_coverage.py) · [Applied AI portfolio](https://github.com/r-aaron-graham/AI-ML-Portfolio)

## Reviewer demo

This is a local engineering prototype. Use synthetic data for demonstrations.

From a clean checkout, run this smoke test with Python 3.10 or later:

```bash
python -m unittest discover -s tests -v
```

The test starts two loopback HTTP servers on temporary ports. It fetches the
page and its CSS and JavaScript, lists a fixture model, and sends the synthetic
text `Synthetic test input.` through the app's Ollama adapter. The expected
reply is `Synthetic fixture response.` No model download, API key, patient
data, or third-party package is needed. The fixture checks HTTP wiring and
static assets. Model quality, dictation, and clinical validity are outside
this demo.

## Why prediction coverage matters

Suppose a batch has two cases and a new model returns only one output. The [regression test](tests/test_benchmark_coverage.py) deliberately leaves a previous answer in the second case. The scorer must report the missing output even if the saved answer matches the reference perfectly.

| Measure | Two-case fixture |
| --- | ---: |
| Predictions scored / cases attempted | 1/2 |
| Pass rate among scored predictions | 1/1 |
| Pass rate across attempted cases | 1/2 |

`score_cases` accepts embedded outputs, a sequence, an ID mapping or a callback. Pass one external source at most. Missing external results appear in `errors` and `unscored`. The report keeps `aggregate.pass_rate` for scored pairs, adds `coverage` and `pass_rate_all` for the attempted batch, and flags truncation by `max_cases`. An empty batch has no denominator, so both new rates are null.

These metrics describe text comparison and execution coverage. The example uses synthetic strings and a fixture threshold of 0.5.

## Highlights

- Local browser UI served by Python
- Local Ollama inference
- Optional Whisper-based dictation
- Report drafting workflow with template-driven structure
- Differential diagnosis mode
- Guideline lookup mode
- Startup RAG index from local datasets
- Persistent RAG library with training and rating support
- Benchmark dataset loading and scoring
- Local settings, logs, and history

## Architecture Summary

RadCopilot combines several responsibilities in one local modular application:

- **Python bootstrap + server** for startup, routing, logging, and local services
- **Browser UI** for templates, findings entry, report rendering, settings, and review
- **Ollama** for LLM-based generation and repair passes
- **Whisper** for optional speech-to-text
- **RAG layer** for retrieval from findings-to-impression examples
- **Local persistence** through JSONL files, local datasets, history storage, and browser localStorage

## Runtime Requirements

### Required

- Python 3.10 or later
- [Ollama](https://ollama.com/) installed and available on the local machine
- A local model pulled into Ollama
- A modern web browser

### Optional

- `openai-whisper` for dictation
- `scikit-learn` and `numpy` for retrieval/vectorization features

## Default Runtime Settings

- **Local server port:** `7432`
- **Default Ollama URL:** `http://localhost:11434`
- **Default startup template:** `CT Chest`

## Quick Start

1. Install Python 3.10 or later.
2. Install Ollama.
3. Pull at least one local model in Ollama.
4. Start Ollama if it is not already running.
5. Run the application:

```bash
python -m radcopilot
```

Use `python -m radcopilot --help` to check the entry point without launching the server. Keep the app on loopback and stop it with Ctrl+C.
