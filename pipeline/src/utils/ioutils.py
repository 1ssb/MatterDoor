"""Minimal logging utilities for the vlm_outpaint pipeline."""

import logging


def get_logger() -> logging.Logger:
    """Get the main pipeline logger."""
    return logging.getLogger('flux_pipeline')

