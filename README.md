# Neuroscope v0.1

Neuroscope is a small researcher-oriented tool for inspecting transformer neurons. It runs a GPT-2 model on a text corpus, captures activations from a chosen layer, clusters neurons by their activation patterns, and surfaces example tokens/snippets that strongly activate each neuron. The results are exported as a JSON feature map that can be browsed in a Streamlit viewer.

## Features
- GPT-2 activation capture with configurable layer, sequence length, and token budget.
- Simple text corpus loader for newline-delimited corpora.
- KMeans clustering over neuron activation vectors.
- JSON export with per-cluster neuron summaries and token examples.
- Streamlit viewer for interactive exploration.
- Typer-based CLI wiring the entire pipeline.

## Installation

```bash
pip install .
# or during development
pip install -e .
```

Dependencies: Python 3.11+, PyTorch, Transformers, scikit-learn, Typer, Streamlit. A future wheel (`pip install neuroscope`) will ship the same resources.

## Quickstart

1. Prepare a corpus (or rely on the bundled `neuroscope.examples.sample_text.txt`).
2. Run the pipeline with your own corpus:

```bash
neuroscope scan --text-file path/to/corpus.txt --output outputs/feature_map.json
```

Useful options:

- `--text-file`: custom corpus path. If omitted, the bundled sample is used.
- `--output`: output feature-map path (default `feature_map.json`).
- `--layer-index`: transformer block to inspect (0-based). Default: `3`.
- `--max-tokens`: overall token budget (default `5000`).
- `--num-clusters`: number of KMeans clusters (default `20`).
- `--top-tokens`: examples per neuron (default `15`).

3. Try the bundled sample quickly:

```bash
neuroscope scan --output outputs/sample_feature_map.json
```

4. Explore the output (viewer ships inside the installed package, so this works even from a wheel install):

```bash
streamlit run -m neuroscope.viewer.app
```

Inside the app you can upload the JSON file or point it to a local path via the sidebar. Because the viewer is a module (`neuroscope.viewer.app`), the same command works from any environment after `pip install neuroscope`.

5. Inspect metadata via CLI:

```bash
neuroscope stats outputs/feature_map.json
```

## Viewer Notes
- Sidebar lets you upload a JSON or point to a path.
- Select a cluster to see its neurons, then drill into examples.
- Token examples report both the activation magnitude and the source text snippet for context.

## Development
- The project is structured as a small package with separate modules for config, data loading, model interaction, clustering, exporting, and the CLI.
- Run formatting/linting as desired (e.g., `ruff`, `black` if you install the optional `dev` extras).

Have fun poking at neurons!