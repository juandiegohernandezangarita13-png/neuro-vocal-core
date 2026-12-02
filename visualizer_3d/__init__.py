"""Real-time GPU-accelerated 3D WebGL visualizer & WebSocket telemetry server."""

from visualizer_3d.server import (
    REGION_DEFS,
    BrainVisualizerServer,
    compute_anatomical_3d_layout,
)

__all__ = [
    "REGION_DEFS",
    "BrainVisualizerServer",
    "compute_anatomical_3d_layout",
]
