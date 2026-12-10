"""Converter entry point, declared in pyproject.toml under [tool.xfc.converter].

The Converter API comes from xfc-core, which the manager puts on the path at runtime
(and `uv sync` installs for development). This module is imported only inside a worker
process, so importing heavy dependencies at the top is fine.
"""

from __future__ import annotations

from xfc_core.converter import Converter, Job, Progress, Result


class PillowConverter(Converter):
    """Raster image conversions with Pillow: PNG, JPEG, WebP, GIF, BMP, TIFF"""

    def convert(self, job: Job, progress: Progress) -> Result:
        # job.source / job.target: format ids of this step
        # job.input / job.output:  paths (or objects, for internal xfc/* formats)
        # job.options:            validated options for this conversion
        raise NotImplementedError
