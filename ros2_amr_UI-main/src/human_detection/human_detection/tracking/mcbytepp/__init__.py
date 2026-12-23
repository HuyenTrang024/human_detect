"""McByte++ (ByteTrack + mask EdgeTAM lan truyền theo thời gian + GMC + ReID nhận lại người), chạy online.
Chuyển từ https://github.com/tstanczyk95/McBytePlusPlus (Apache-2.0). Xem tracker.py và mask_stream.py."""

from .reid import ReIDEmbedder
from .tracker import McBytePPTracker, STrack, TrackState

__all__ = ["McBytePPTracker", "ReIDEmbedder", "STrack", "TrackState", "StreamingMaskManager"]


def __getattr__(name):
    # mask_stream cần torch + EdgeTAM (sam2): chỉ import khi thật sự dùng mask
    if name == "StreamingMaskManager":
        from .mask_stream import StreamingMaskManager
        return StreamingMaskManager
    raise AttributeError(name)
