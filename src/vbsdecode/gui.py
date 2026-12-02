"""Backward-compatible re-export façade for the VBS GUI modules.

All public and test-visible names that used to live in ``gui.py`` are
re-exported here so that existing ``from vbsdecode.gui import …`` and
``monkeypatch.setattr(gui_module, …)`` patterns keep working.
"""

from __future__ import annotations

# Block decode re-export (tests monkeypatch this on gui_module)
from .block_decode import decode_frame_blocks  # noqa: F401

# Inspector class + entry point
from .gui_inspector import (  # noqa: F401
    VbsInspector,
    run_vbs_inspector,
)

# Rendering
from .gui_rendering import (  # noqa: F401
    render_frame as _render_frame,
)

# Slot helpers
from .gui_slots import (  # noqa: F401
    raw_display_gray as _raw_display_gray,
)

# Types & constants
from .gui_types import (  # noqa: F401
    FrameGeometry,
    GotoGroup,
    SlotInfo,
    ViewState,
)
