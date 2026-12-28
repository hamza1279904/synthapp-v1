"""SynthLayer: Local-first privacy proxy for AI analytics."""

from synthlayer.engine import PrivacyLayer
from synthlayer.llm import AskError
from synthlayer.sqlguard import SQLRejected
from synthlayer.synth import SynthConfig

__all__ = ["PrivacyLayer", "SynthConfig", "AskError", "SQLRejected", "__version__"]
__version__ = "0.10.0"
