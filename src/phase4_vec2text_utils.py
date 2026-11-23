"""
Utilities for Phase 4 Vec2Text privacy experiments.

This module uses the GTR SentenceTransformer-specific Vec2Text checkpoints:

    ielabgroup/vec2text_gtr-base-st_inversion
    ielabgroup/vec2text_gtr-base-st_corrector

These checkpoints are intended for embeddings produced by:

    SentenceTransformer("sentence-transformers/gtr-t5-base").encode(...)

which matches the canonical embedding family used by this project.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


INVERSION_MODEL_NAME = "ielabgroup/vec2text_gtr-base-st_inversion"
CORRECTOR_MODEL_NAME = "ielabgroup/vec2text_gtr-base-st_corrector"


def choose_device(requested: str = "auto") -> torch.device:
    """Choose CUDA -> Apple MPS -> CPU when requested='auto'."""

    requested = requested.lower()

    if requested != "auto":
        return torch.device(requested)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_gtr_st_corrector(device: torch.device) -> Any:
    """Load the SentenceTransformer-GTR inversion + corrector checkpoints."""

    import vec2text

    print("Loading Vec2Text inversion checkpoint:")
    print(f"  {INVERSION_MODEL_NAME}")

    inversion_model = (
        vec2text.models.InversionModel
        .from_pretrained(INVERSION_MODEL_NAME)
        .to(device)
        .eval()
    )

    print("Loading Vec2Text corrector checkpoint:")
    print(f"  {CORRECTOR_MODEL_NAME}")

    corrector_model = (
        vec2text.models.CorrectorEncoderModel
        .from_pretrained(CORRECTOR_MODEL_NAME)
        .to(device)
        .eval()
    )

    # Present in the checkpoint authors' example; avoids unnecessary dispatch.
    corrector_model.config.dispatch_batches = None

    print("Building Vec2Text corrector...")

    return vec2text.load_corrector(
        inversion_model,
        corrector_model,
    )


def invert_numpy_embeddings(
    embeddings: np.ndarray,
    corrector: Any,
    device: torch.device,
    num_steps: int = 5,
    sequence_beam_width: int = 0,
) -> list[str]:
    """Invert a NumPy batch of shape (batch, 768) into text."""

    import vec2text

    tensor = torch.as_tensor(
        embeddings,
        dtype=torch.float32,
        device=device,
    )

    kwargs = {
        "embeddings": tensor,
        "corrector": corrector,
        "num_steps": num_steps,
    }

    if sequence_beam_width > 0:
        kwargs["sequence_beam_width"] = sequence_beam_width

    return vec2text.invert_embeddings(**kwargs)
