"""
Enhanced encoders for THeGraL-AD model optimization.

This module provides the new heterogeneous node encoding implementations
that distinguish between continuous and discrete node types according to
the paper requirements.
"""

from .heterogeneous_node_encoder import HeterogeneousNodeEncoder
from .node_type_aware_encoder import NodeTypeAwareEncoder
from .registry import register_encoders

# Auto-register encoders when module is imported
register_encoders()

__all__ = [
    'HeterogeneousNodeEncoder',
    'NodeTypeAwareEncoder'
]