"""Service package exports.

Keep this module side-effect free so importing submodules (for example,
retrieval-only eval scripts) does not eagerly initialize the full pipeline.
"""

__all__: list[str] = []
