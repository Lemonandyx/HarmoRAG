"""Runtime factories for HarmoRAG components."""

from __future__ import annotations


def get_device() -> str:
    """Return the default PyTorch device without selecting a CUDA device."""

    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def get_generator(config, **params):
    """Construct the vLLM adapter supported by the HarmoRAG pipeline."""

    framework = str(config["framework"]).lower()
    if framework != "vllm":
        raise ValueError(
            "HarmoRAG's progressive serving path requires framework='vllm'; "
            f"received {framework!r}."
        )
    from harmorag.generator import VLLMGenerator

    return VLLMGenerator(config, **params)


def get_reranker(config):
    """Report that reranking is unavailable in this package."""

    raise NotImplementedError(
        "HarmoRAG does not include a reranker implementation. "
        "Set use_reranker: false or provide a project-specific reranker."
    )


__all__ = ["get_device", "get_generator", "get_reranker"]
