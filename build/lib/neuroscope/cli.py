"""Command-line interface for Neuroscope."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import List, Optional

import typer

from .cluster import cluster_neurons
from .config import ClusteringConfig, ExportConfig, ModelConfig
from .data import load_text_corpus
from .export import export_feature_map
from .model_hooks import collect_layer_activations, load_model_and_tokenizer

app = typer.Typer(help="Neuroscope: inspect transformer neurons via clustering.")


def _load_corpus(text_file: Optional[Path], allow_default: bool = True) -> tuple[List[str], str]:
    """Load a corpus either from a user-provided path or the bundled sample."""

    if text_file:
        texts = load_text_corpus(str(text_file))
        return texts, str(text_file)

    if not allow_default:
        raise typer.BadParameter("A text file path is required for this command.")

    data_file = resources.files("neuroscope.examples").joinpath("sample_text.txt")
    with resources.as_file(data_file) as bundled_path:
        texts = load_text_corpus(str(bundled_path))
        return texts, "bundled examples/sample_text.txt"


def _run_pipeline(
    texts: List[str],
    output_path: Path,
    model_name: str,
    layer_index: int,
    max_seq_len: int,
    max_tokens_total: int,
    num_clusters: int,
    random_state: int,
    max_iter: int,
    n_init: int,
    example_neurons_per_cluster: int,
    top_tokens_per_neuron: int,
) -> None:
    typer.echo(f"Loaded {len(texts)} lines.")

    model_cfg = ModelConfig(
        model_name=model_name,
        layer_index=layer_index,
        max_seq_len=max_seq_len,
        max_tokens_total=max_tokens_total,
    )
    clustering_cfg = ClusteringConfig(
        num_clusters=num_clusters,
        random_state=random_state,
        max_iter=max_iter,
        n_init=n_init,
    )
    export_cfg = ExportConfig(
        example_neurons_per_cluster=example_neurons_per_cluster,
        top_tokens_per_neuron=top_tokens_per_neuron,
    )

    typer.echo(f"Loading model {model_cfg.model_name}...")
    model, tokenizer = load_model_and_tokenizer(model_cfg)

    typer.echo("Collecting activations...")
    dataset = collect_layer_activations(texts, model, tokenizer, model_cfg)
    typer.echo(f"Collected {dataset.num_tokens} tokens across {dataset.num_neurons} neurons.")

    typer.echo("Clustering neurons...")
    clustering_result = cluster_neurons(dataset, clustering_cfg, export_cfg.top_tokens_per_neuron)
    typer.echo(f"Derived {len(clustering_result.clusters)} clusters (inertia={clustering_result.inertia:.2f}).")

    typer.echo("Exporting feature map...")
    output = export_feature_map(
        str(output_path),
        dataset,
        clustering_result,
        model_cfg,
        clustering_cfg,
        export_cfg,
    )
    typer.echo(f"Done. Feature map written to {output}")


@app.command("scan")
def scan(
    text_file: Optional[Path] = typer.Option(
        None,
        "--text-file",
        "-t",
        help="Path to a custom corpus. Defaults to the bundled sample_text.txt.",
    ),
    output_path: Path = typer.Option(
        Path("feature_map.json"),
        "--output",
        "-o",
        help="Where to write the feature map JSON.",
        show_default=True,
    ),
    model_name: str = typer.Option("gpt2", "--model-name", help="Hugging Face model identifier."),
    layer_index: int = typer.Option(3, "--layer-index", min=0, help="Transformer block index to inspect."),
    max_seq_len: int = typer.Option(128, "--max-seq-len", help="Tokenization truncation length per sample."),
    max_tokens_total: int = typer.Option(5000, "--max-tokens", help="Total token budget across the corpus."),
    num_clusters: int = typer.Option(20, "--num-clusters", min=1, help="Number of clusters for KMeans."),
    random_state: int = typer.Option(42, "--random-state", help="Random seed for clustering."),
    max_iter: int = typer.Option(300, "--max-iter", help="Max iterations for KMeans."),
    n_init: int = typer.Option(10, "--n-init", help="Number of centroid initializations for KMeans."),
    example_neurons_per_cluster: int = typer.Option(10, "--example-neurons", min=1, help="Neurons to export per cluster."),
    top_tokens_per_neuron: int = typer.Option(15, "--top-tokens", min=1, help="Top activating tokens per neuron."),
) -> None:
    """Run the full Neuroscope pipeline and export a feature map."""

    texts, corpus_label = _load_corpus(text_file, allow_default=True)
    typer.echo(f"Using corpus: {corpus_label}")
    _run_pipeline(
        texts=texts,
        output_path=output_path,
        model_name=model_name,
        layer_index=layer_index,
        max_seq_len=max_seq_len,
        max_tokens_total=max_tokens_total,
        num_clusters=num_clusters,
        random_state=random_state,
        max_iter=max_iter,
        n_init=n_init,
        example_neurons_per_cluster=example_neurons_per_cluster,
        top_tokens_per_neuron=top_tokens_per_neuron,
    )


@app.command("run")
def run_alias(
    corpus_path: Path = typer.Argument(..., help="Path to the text corpus file."),
    output_path: Path = typer.Argument(..., help="Where to write the feature map JSON."),
    model_name: str = typer.Option("gpt2", "--model-name", help="Hugging Face model identifier."),
    layer_index: int = typer.Option(3, "--layer-index", min=0, help="Transformer block index to inspect."),
    max_seq_len: int = typer.Option(128, "--max-seq-len", help="Tokenization truncation length per sample."),
    max_tokens_total: int = typer.Option(5000, "--max-tokens", help="Total token budget across the corpus."),
    num_clusters: int = typer.Option(20, "--num-clusters", min=1, help="Number of clusters for KMeans."),
    random_state: int = typer.Option(42, "--random-state", help="Random seed for clustering."),
    max_iter: int = typer.Option(300, "--max-iter", help="Max iterations for KMeans."),
    n_init: int = typer.Option(10, "--n-init", help="Number of centroid initializations for KMeans."),
    example_neurons_per_cluster: int = typer.Option(10, "--example-neurons", min=1, help="Neurons to export per cluster."),
    top_tokens_per_neuron: int = typer.Option(15, "--top-tokens", min=1, help="Top activating tokens per neuron."),
) -> None:
    """Backward-compatible alias for `scan`."""

    typer.echo("`neuroscope run` is deprecated; prefer `neuroscope scan`.")
    texts, corpus_label = _load_corpus(corpus_path, allow_default=False)
    typer.echo(f"Using corpus: {corpus_label}")
    _run_pipeline(
        texts=texts,
        output_path=output_path,
        model_name=model_name,
        layer_index=layer_index,
        max_seq_len=max_seq_len,
        max_tokens_total=max_tokens_total,
        num_clusters=num_clusters,
        random_state=random_state,
        max_iter=max_iter,
        n_init=n_init,
        example_neurons_per_cluster=example_neurons_per_cluster,
        top_tokens_per_neuron=top_tokens_per_neuron,
    )


@app.command()
def stats(feature_map: Path = typer.Argument(..., help="Feature map JSON produced by `neuroscope scan`.")):
    """Print a quick summary of an exported feature map."""

    with feature_map.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    meta = data.get("meta", {})
    clusters = data.get("clusters", [])
    typer.echo(f"Model: {meta.get('model', {}).get('name')} layer {meta.get('model', {}).get('layer_index')}")
    typer.echo(f"Tokens: {meta.get('corpus', {}).get('num_tokens')} | Clusters: {len(clusters)}")
    typer.echo("Cluster sizes:")
    for cluster in clusters:
        typer.echo(f"  • Cluster {cluster.get('cluster_id')}: {cluster.get('total_neurons')} neurons")


def main():
    app()


if __name__ == "__main__":
    main()

