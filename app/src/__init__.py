"""Prajapatt AI model interfaces."""

__version__ = "0.1.0"
__author__ = "Abhishek Prajapatt"

__all__ = ["PrajapattAI", "PrajapattAIModel", "MiniAI", "MiniAIModel"]


def __getattr__(name: str):
    if name in __all__:
        from .core.model import PrajapattAI, PrajapattAIModel

        exports = {
            "PrajapattAI": PrajapattAI,
            "PrajapattAIModel": PrajapattAIModel,
            "MiniAI": PrajapattAI,
            "MiniAIModel": PrajapattAIModel,
        }
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
