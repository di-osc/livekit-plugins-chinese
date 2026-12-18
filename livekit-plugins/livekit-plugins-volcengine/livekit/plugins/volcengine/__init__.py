from .llm import LLM
from .stt import STT
from .tts import TTS
from .realtime import RealtimeModel, SeedDuplex
from .seed_realtime import SeedRealtime
from .seed_tts import SeedTTS
from .version import __version__

__all__ = [
    "TTS",
    "LLM",
    "STT",
    "SeedDuplex",
    "SeedRealtime",
    "RealtimeModel",
    "SeedTTS",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class VolcenginePlugin(Plugin):
    def __init__(self):
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(VolcenginePlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
