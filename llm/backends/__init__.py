from .base import CapacityError, Hit, MemoryBackend
from .slots import SlotBank
from .stub import BACKENDS as _STUBS, KeywordBackend, TfidfBackend
from .tinyhippo import TinyHippoBackend, TinyHippoCortexBackend

BACKENDS = {**_STUBS, TinyHippoBackend.name: TinyHippoBackend,
            TinyHippoCortexBackend.name: TinyHippoCortexBackend}

__all__ = ["BACKENDS", "CapacityError", "Hit", "KeywordBackend", "MemoryBackend", "SlotBank",
           "TfidfBackend", "TinyHippoBackend", "TinyHippoCortexBackend"]
