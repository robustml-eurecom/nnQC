"""Organ-name text embeddings from Qwen3-Embedding-0.6B.

Run this once before training and save the result. ``OrganNameExpert`` then reads
the saved vectors, so the 0.6B text model does not load during training::

    organ_names = ["spleen", "liver", "prostate"]
    organ_embeddings = embed_organ_names(organ_names)
    torch.save(dict(zip(organ_names, organ_embeddings)), "organ_embeddings.pt")

The pooling follows the model card: the hidden state of the last real token,
then L2 normalization. Organ names are "documents" in the model card terms,
thus they get no instruction prompt.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

QWEN3_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QWEN3_EMBEDDING_DIM = 1024


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Take the hidden state of the last real (not padding) token of each sequence.

    This works for left and right padding.
    """
    batch_size = last_hidden_states.shape[0]
    sequence_length = attention_mask.shape[1]

    # Index of the last position where the attention mask is 1.
    positions = torch.arange(sequence_length, device=attention_mask.device)
    last_real_token_index = (attention_mask * positions).argmax(dim=1)

    batch_index = torch.arange(batch_size, device=last_hidden_states.device)

    return last_hidden_states[batch_index, last_real_token_index]


@torch.no_grad()
def embed_organ_names(
    organ_names: Sequence[str],
    model_name: str = QWEN3_EMBEDDING_MODEL,
    device: str | torch.device = "cpu",
    max_length: int = 64,
) -> torch.Tensor:
    """Return L2-normalized text embeddings [len(organ_names), 1024] for organ names."""
    from monai.utils import optional_import

    transformers, has_transformers = optional_import("transformers")
    if not has_transformers:
        raise ImportError("embed_organ_names needs the 'transformers' package.")

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name, padding_side="left")
    text_model = transformers.AutoModel.from_pretrained(model_name).to(device).eval()

    tokens = tokenizer(
        list(organ_names),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)

    model_output = text_model(**tokens)
    pooled_embeddings = last_token_pool(model_output.last_hidden_state, tokens["attention_mask"])

    return F.normalize(pooled_embeddings.float(), p=2, dim=1).cpu()


# ---------------------------------------------------------------------------
# Precomputed embeddings of the organ names of all tasks
# ---------------------------------------------------------------------------

DEFAULT_ORGAN_EMBEDDINGS_PATH = Path(__file__).parent / "assets" / "qwen3_organ_embeddings.pt"


def load_organ_embeddings(
    organ_names: Sequence[str], embeddings_path: str | Path | None = None
) -> torch.Tensor:
    """Return the saved embeddings [len(organ_names), 1024] of ``organ_names``, in that order."""
    saved_embeddings = torch.load(
        embeddings_path or DEFAULT_ORGAN_EMBEDDINGS_PATH, map_location="cpu", weights_only=True
    )

    missing_names = [name for name in organ_names if name not in saved_embeddings]
    if missing_names:
        raise KeyError(
            f"No saved embedding for {missing_names}. Run python -m nnqc.v2.text_embeddings."
        )

    return torch.stack([saved_embeddings[name] for name in organ_names])


def main() -> None:
    """Embed the organ names of all the tasks once, and save {name: embedding}."""
    from nnqc.v2.data import TASKS

    organ_names = sorted({name for task in TASKS.values() for name in task.organ_names})
    embeddings = embed_organ_names(organ_names)

    DEFAULT_ORGAN_EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(zip(organ_names, embeddings)), DEFAULT_ORGAN_EMBEDDINGS_PATH)

    print(f"saved {len(organ_names)} organ embeddings to {DEFAULT_ORGAN_EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
