"""
Core data structures and interfaces for THeGraL-AD model optimization.

This module provides the foundational data structures and abstract base classes
that define the interfaces for all major components in the enhanced model architecture.
"""

from .data_structures import NodeInfo, TemporalEdge, THEGData, ModelConfig, NodeTypeRegistry
from .base_classes import (
    BaseHeterogeneousEncoder,
    BaseTHEGConstructor, 
    BaseAttentionModule,
    BaseNCDEProcessor,
    BaseDecoder,
    BaseAnomalyScorer,
    BaseThresholder
)

__all__ = [
    # Data structures
    'NodeInfo',
    'TemporalEdge', 
    'THEGData',
    'ModelConfig',
    'NodeTypeRegistry',
    
    # Base classes
    'BaseHeterogeneousEncoder',
    'BaseTHEGConstructor',
    'BaseAttentionModule', 
    'BaseNCDEProcessor',
    'BaseDecoder',
    'BaseAnomalyScorer',
    'BaseThresholder'
]