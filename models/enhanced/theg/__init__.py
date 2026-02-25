"""
Enhanced Temporal Heterogeneous Evolving Graph (THEG) components.

This module contains the corrected THEG constructor that implements
self-temporal and neighbor-temporal edges according to paper formulas.
"""

from .self_temporal_edge_builder import SelfTemporalEdgeBuilder
from .theg_constructor import THEGConstructor

__all__ = [
    'SelfTemporalEdgeBuilder',
    'THEGConstructor'
]