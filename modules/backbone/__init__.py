"""Backbone Module.

This module provides the core feature extraction capabilities for the robotics pipeline.
It handles instantiating convolutional (ResNet-18) and transformer (ViT-Tiny) backbones 
without classification heads to yield raw spatial embeddings.
"""

from .config import BackboneConfig
from .core import get_backbone

__all__ = ["BackboneConfig", "get_backbone"]
