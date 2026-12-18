from .llm import LLM
from .realtime import (
    ClonedVoiceId,
    Modalities,
    QwenAudioLive,
    QwenAudioLiveDelegation,
    QwenAudioLiveResponses,
    QwenAudioLiveSession,
    QwenAudioRealtime,
    QwenAudioTurnDetection,
    QwenOmniRealtime,
    QwenOmniTurnDetection,
    RealtimeModelName,
    RealtimeSession,
    Region,
    SemanticVadOptions,
    ServerVadOptions,
    SmartTurnOptions,
    SystemVoice,
    TurnDetection,
    Voice,
)
from .stt import STT
from .tts import TTS
from .realtime.warmup import WarmupModel, WarmupSession
from .version import __version__

__all__ = [
    "TTS",
    "LLM",
    "STT",
    "QwenAudioLive",
    "QwenAudioLiveDelegation",
    "QwenAudioLiveResponses",
    "QwenAudioLiveSession",
    "QwenAudioRealtime",
    "QwenAudioTurnDetection",
    "QwenOmniRealtime",
    "QwenOmniTurnDetection",
    "RealtimeSession",
    "RealtimeModelName",
    "SystemVoice",
    "ClonedVoiceId",
    "Voice",
    "Modalities",
    "Region",
    "SemanticVadOptions",
    "ServerVadOptions",
    "SmartTurnOptions",
    "TurnDetection",
    "WarmupModel",
    "WarmupSession",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class AliyunPlugin(Plugin):
    def __init__(self):
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(AliyunPlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
