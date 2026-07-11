"""Configuration Dataclasses for the Backbone Module.

This file defines the strict type-hinted configuration for initializing 
backbones, preventing the use of inline magic strings or unstructured dictionaries.
"""
from dataclasses import dataclass

@dataclass
class BackboneConfig:
    """Configuration class for the Backbone module.

    Attributes:
        name: Architecture name. One of 'resnet18' or 'vit_tiny'.
        pretrained: If True, load ImageNet-pretrained weights. 
        
        Note: For unsupervised robotic evaluation, this should typically be False 
        to ensure representations are learned purely from scratch.
    """
    name: str = "resnet18"
    pretrained: bool = False
