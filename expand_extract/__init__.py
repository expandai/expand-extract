"""Expand Extract: structured extraction with Gemma 4, a LoRA and pointer heads. See README.md."""

__all__ = ['ExtractModel']


def __getattr__(name: str):
    if name == 'ExtractModel':  # imported on use: the API module pulls in nothing heavy, but keep the package import free
        from expand_extract.api import ExtractModel
        return ExtractModel
    raise AttributeError(name)
