"""Clean-room Gemma 4 12B full-duplex dialogue package (`v09`)."""

from .session import BackchannelResult
from .tags import ScopeCarrier, extract_avatar_tags, prepare_speech, strip_all_tags, strip_voice_tags

__all__ = [
    "BackchannelResult",
    "ScopeCarrier",
    "extract_avatar_tags",
    "prepare_speech",
    "strip_all_tags",
    "strip_voice_tags",
]
