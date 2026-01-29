"""
LLM Builder - creates LLM packages for Decloud
LLM as feature extractor: entire model = encoder (private), head = MLP classifier (sent).
Output format identical to classification: config.json + embeddings.safetensors + head.safetensors
Trainer uses their own private labels — same flow as classification.
"""
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch
import torch.nn as nn
import numpy as np
from safetensors.torch import save_file as save_safetensors
from rich.console import Console
from rich.progress import Progress

from config import PACKAGES_DIR
from model_builder import DATASET_CONFIG

console = Console()


# ═══════════════════════════════════════════════════════════════════════════════
# Text loading
# ═══════════════════════════════════════════════════════════════════════════════

# Map dataset name -> (HF dataset path, config, split, text_field)
LLM_DATASET_MAP = {
    "Imdb": ("imdb", None, "test", "text"),
    "Sst2": ("glue", "sst2", "validation", "sentence"),
    "AgNews": ("ag_news", None, "test", "text"),
    "YelpReviews": ("yelp_review_full", None, "test", "text"),
    "AmazonPolarity": ("amazon_polarity", None, "test", "content"),
    "RottenTomatoes": ("rotten_tomatoes", None, "test", "text"),
    "Dbpedia": ("dbpedia_14", None, "test", "content"),
    "TwentyNewsgroups": ("SetFit/20_newsgroups", None, "test", "text"),
    "SmsSpam": ("sms_spam", None, "train", "sms"),
    "BoolQ": ("boolq", None, "validation", "question"),
    "Snli": ("snli", None, "test", "premise"),
    "Mnli": ("glue", "mnli", "validation_matched", "premise"),
    "Mrpc": ("glue", "mrpc", "validation", "sentence1"),
}


def load_llm_texts(dataset_name: str, limit: int = 500) -> List[str]:
    """Load text samples for embedding computation."""

    if dataset_name in LLM_DATASET_MAP:
        try:
            from datasets import load_dataset

            ds_path, ds_config, ds_split, text_field = LLM_DATASET_MAP[dataset_name]

            ds = load_dataset(ds_path, ds_config, split=ds_split)
            texts = [str(row[text_field]) for row in ds.select(range(min(limit, len(ds))))]

            # Filter empty
            texts = [t for t in texts if len(t.strip()) > 10]

            if texts:
                return texts[:limit]
        except Exception as e:
            console.print(f"[yellow]Could not load {dataset_name}: {e}[/yellow]")

    # Fallback: synthetic prompts
    console.print(f"[dim]Using synthetic text data for {dataset_name}[/dim]")
    templates = [
        "The following is a review of a product: This product is",
        "In this article, we will discuss the topic of",
        "Breaking news: Scientists have discovered a new",
        "Question: What is the meaning of life? Answer:",
        "Once upon a time, in a land far away, there was a",
        "The quick brown fox jumps over the lazy dog and then",
        "Machine learning is a subset of artificial intelligence that",
        "The capital city has a population of approximately",
        "Research shows that regular exercise can improve",
        "In the year 2025, technology has advanced to the point where",
    ]
    texts = []
    for i in range(limit):
        texts.append(f"{templates[i % len(templates)]} sample number {i}.")
    return texts


# ═══════════════════════════════════════════════════════════════════════════════
# Embedding computation (mean pooling)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_llm_embeddings(
    model,
    tokenizer,
    texts: List[str],
    max_seq_len: int = 256,
    batch_size: int = 4,
    device: str = "cpu",
) -> np.ndarray:
    """
    Run texts through the entire LLM and extract pooled embeddings.

    Uses output_hidden_states to get the last hidden state,
    then mean-pools over non-padding tokens -> [N, hidden_dim].
    """
    model = model.to(device)
    model.eval()

    all_embeddings = []

    with torch.no_grad():
        with Progress() as progress:
            task = progress.add_task("Computing embeddings...", total=len(texts))

            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]

                tokens = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=max_seq_len,
                ).to(device)

                outputs = model(**tokens, output_hidden_states=True)

                # Last hidden state: [B, seq_len, hidden_dim]
                hidden_states = outputs.hidden_states[-1]
                attention_mask = tokens["attention_mask"]

                # Mean pooling over non-padding tokens
                mask_expanded = attention_mask.unsqueeze(-1).float()
                sum_hidden = (hidden_states * mask_expanded).sum(dim=1)
                sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
                pooled = sum_hidden / sum_mask  # [B, hidden_dim]

                all_embeddings.append(pooled.cpu().float().numpy())
                progress.advance(task, len(batch_texts))

    return np.concatenate(all_embeddings, axis=0)


# ═══════════════════════════════════════════════════════════════════════════════
# MLP head creation
# ═══════════════════════════════════════════════════════════════════════════════

def build_mlp_head_config(hidden_dim: int, num_classes: int) -> Dict[str, Any]:
    """Build a standard MLP classification head config."""
    return {
        "layers": [
            {"type": "Linear", "params": {"in_features": hidden_dim, "out_features": 256}},
            {"type": "ReLU", "params": {}},
            {"type": "Dropout", "params": {"p": 0.2}},
            {"type": "Linear", "params": {"in_features": 256, "out_features": num_classes}},
        ]
    }


def create_mlp_head_weights(hidden_dim: int, num_classes: int) -> Dict[str, torch.Tensor]:
    """Create initial MLP head weights (random init) matching DynamicHead format."""
    layers = nn.ModuleList([
        nn.Linear(hidden_dim, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes),
    ])

    # Build state dict with correct ModuleList indices
    weights = {}
    for i, layer in enumerate(layers):
        for key, tensor in layer.state_dict().items():
            weights[f"layers.{i}.{key}"] = tensor.clone()

    return weights


# ═══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════════

def create_llm_package(
    model_path: str,
    dataset_name: str,
    output_dir: Optional[str] = None,
    split_ratio: float = 0.75,
    num_samples: int = 500,
    max_seq_len: int = 256,
    batch_size: int = 4,
) -> Optional[Path]:
    """
    Create Decloud LLM package.

    The entire LLM acts as a feature extractor (encoder).
    Head is a fresh MLP classifier.
    Output format is identical to classification packages.

    Args:
        model_path: HuggingFace model ID (e.g. "gpt2") or local path
        dataset_name: Dataset name (must exist in DATASET_CONFIG)
        output_dir: Output directory
        split_ratio: Unused (kept for API compatibility)
        num_samples: Number of text samples for embeddings
        max_seq_len: Max sequence length for tokenization
        batch_size: Batch size for inference

    Returns:
        Path to created package or None on error
    """

    # Get num_classes from dataset config
    if dataset_name not in DATASET_CONFIG:
        console.print(f"[red]Unknown dataset: {dataset_name}[/red]")
        return None

    _, num_classes, _ = DATASET_CONFIG[dataset_name]

    if output_dir:
        output = Path(output_dir)
    else:
        output = PACKAGES_DIR / f"{dataset_name}_llm"

    output.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ═══════════════════════════════════════════════════════════════
    # 1. Load model + tokenizer
    # ═══════════════════════════════════════════════════════════════
    console.print(f"\n[cyan]Loading LLM: {model_path}...[/cyan]")
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            device_map=device if device == "cpu" else "auto",
            trust_remote_code=True,
        )
        model.eval()

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        console.print(f"[green]✓ Loaded: {type(model).__name__}[/green]")
    except Exception as e:
        console.print(f"[red]✗ Failed to load model: {e}[/red]")
        return None

    # ═══════════════════════════════════════════════════════════════
    # 2. Get model info
    # ═══════════════════════════════════════════════════════════════
    hidden_size = model.config.hidden_size if hasattr(model.config, "hidden_size") else None

    if hidden_size is None:
        console.print(f"[red]✗ Cannot determine hidden_size from model config[/red]")
        return None

    total_params = sum(p.numel() for p in model.parameters())

    console.print(f"[green]✓ Hidden size: {hidden_size}[/green]")
    console.print(f"[green]✓ Total params: {total_params:,}[/green]")
    console.print(f"[blue]  Encoder (private): entire model ({total_params:,} params)[/blue]")
    console.print(f"[red]  Head (sent): MLP classifier ({hidden_size} -> 256 -> {num_classes})[/red]")

    # ═══════════════════════════════════════════════════════════════
    # 3. Load text data & compute embeddings
    # ═══════════════════════════════════════════════════════════════
    console.print(f"\n[cyan]Loading text data for {dataset_name}...[/cyan]")
    texts = load_llm_texts(dataset_name, num_samples)
    console.print(f"[green]✓ Loaded {len(texts)} text samples[/green]")

    console.print(f"\n[cyan]Computing embeddings ({device})...[/cyan]")
    try:
        embeddings = compute_llm_embeddings(
            model, tokenizer, texts,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
            device=device,
        )
        console.print(f"[green]✓ Embeddings: {embeddings.shape}[/green]")
    except Exception as e:
        console.print(f"[red]✗ Failed to compute embeddings: {e}[/red]")
        import traceback
        traceback.print_exc()
        return None

    # Free model memory
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ═══════════════════════════════════════════════════════════════
    # 4. Build MLP head config + weights
    # ═══════════════════════════════════════════════════════════════
    console.print(f"\n[cyan]Building classification head...[/cyan]")

    head_config = build_mlp_head_config(hidden_size, num_classes)
    head_weights = create_mlp_head_weights(hidden_size, num_classes)

    head_params = sum(t.numel() for t in head_weights.values())
    console.print(f"[green]✓ Head: MLP with {head_params:,} params[/green]")

    # ═══════════════════════════════════════════════════════════════
    # 5. Build package config
    # ═══════════════════════════════════════════════════════════════
    pkg_config = {
        "head": head_config,
        "metadata": {
            "dataset": dataset_name,
            "embedding_dim": int(embeddings.shape[1]),
            "num_samples": int(embeddings.shape[0]),
            "num_classes": num_classes,
            "encoder_type": "llm",
            "encoder_model": model_path,
            "hidden_size": hidden_size,
        },
    }

    # ═══════════════════════════════════════════════════════════════
    # 6. Save package (same files as classification)
    # ═══════════════════════════════════════════════════════════════
    console.print(f"\n[cyan]Saving to {output}...[/cyan]")

    # config.json
    with open(output / "config.json", "w") as f:
        json.dump(pkg_config, f, indent=2)
    console.print(f"[green]  ✓ config.json[/green]")

    # embeddings.safetensors — standard 2D [N, hidden_dim]
    emb_tensor = torch.tensor(embeddings, dtype=torch.float32)
    save_safetensors({"embeddings": emb_tensor}, str(output / "embeddings.safetensors"))
    emb_size = embeddings.nbytes / 1024 / 1024
    console.print(f"[green]  ✓ embeddings.safetensors ({emb_size:.1f} MB)[/green]")

    # head.safetensors — MLP classifier initial weights
    save_safetensors(head_weights, str(output / "head.safetensors"))
    hw_size = sum(t.numel() * 4 for t in head_weights.values()) / 1024 / 1024
    console.print(f"[green]  ✓ head.safetensors ({hw_size:.1f} MB)[/green]")

    total_size = emb_size + hw_size
    console.print(f"\n[bold green]✓ LLM package created! ({total_size:.1f} MB)[/bold green]")
    console.print(f"[dim]  Format: standard classification (trainer/validator use same code)[/dim]")

    return output
