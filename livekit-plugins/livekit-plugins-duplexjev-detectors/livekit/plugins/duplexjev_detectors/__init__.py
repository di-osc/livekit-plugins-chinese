"""DuplexJev turn detection and interruption detection for LiveKit Agents.

from livekit.plugins import duplexjev_detectors

turn = duplexjev_detectors.TurnDetector()
turn_handling = {
    "turn_detection": turn,
    "interruption": {"mode": duplexjev_detectors.InterruptionDetector(turn)},
}
"""

from livekit.agents import Plugin

from .client import DEFAULT_URL, SAMPLE_RATE, TURN_QUESTION
from .interruption import (
    InterruptionDetector,
    InterruptionStream,
    install,
    interruption_options,
)
from .log import logger
from .turn_detector import (
    TurnDecision,
    TurnDetector,
    TurnDetectorStream,
    get_current_turn_id,
)
from .version import __version__

__all__ = [
    "TurnDetector",
    "TurnDetectorStream",
    "TurnDecision",
    "get_current_turn_id",
    "InterruptionDetector",
    "InterruptionStream",
    "interruption_options",
    "install",
    "DEFAULT_URL",
    "SAMPLE_RATE",
    "TURN_QUESTION",
    "__version__",
]


class DuplexJevDetectorsPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(DuplexJevDetectorsPlugin())

_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
