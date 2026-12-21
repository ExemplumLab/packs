"""ExemplumLab public contributor MCP server package."""

from .client import ExemplumLabAPIError, ExemplumLabClient

__all__ = ["ExemplumLabAPIError", "ExemplumLabClient", "__version__"]
__version__ = "0.2.0"
