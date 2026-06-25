"""Multimodal episode collection built on top of FrankaDataCollector."""

from data_collection_final.config import AppConfig, load_config

__all__ = [
    "AppConfig",
    "CameraEpisodeData",
    "ForceEpisodeData",
    "MultiModalDataCollector",
    "MultiModalEpisodeData",
    "load_config",
]

_COLLECTOR_EXPORTS = {
    "CameraEpisodeData",
    "ForceEpisodeData",
    "MultiModalDataCollector",
    "MultiModalEpisodeData",
}


def __getattr__(name: str):
    if name in _COLLECTOR_EXPORTS:
        from data_collection_final import collector

        value = getattr(collector, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
