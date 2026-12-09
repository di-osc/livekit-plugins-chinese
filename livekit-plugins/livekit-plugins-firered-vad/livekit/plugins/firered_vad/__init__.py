"""FireRed Stream-VAD for LiveKit Agents."""

import logging

from livekit.agents import Plugin

from .vad import VAD, VADStream
from .version import __version__

__all__ = ["VAD", "VADStream", "__version__"]

Plugin.register_plugin(
    Plugin(__name__, __version__, __package__, logging.getLogger(__name__))
)
