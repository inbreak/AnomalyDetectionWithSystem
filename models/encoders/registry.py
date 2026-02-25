"""
Component registration for heterogeneous encoders.

This module registers the new encoder implementations with the global
component registry for easy access and factory pattern usage.
"""

from ..core.base_classes import component_registry
from .heterogeneous_node_encoder import HeterogeneousNodeEncoder
from .node_type_aware_encoder import NodeTypeAwareEncoder


def register_encoders():
    """Register all encoder implementations with the component registry."""
    
    # Register the main heterogeneous encoder
    component_registry.register_encoder(
        name="heterogeneous_node_encoder",
        encoder_class=HeterogeneousNodeEncoder
    )
    
    # Register the advanced node type-aware encoder
    component_registry.register_encoder(
        name="node_type_aware_encoder", 
        encoder_class=NodeTypeAwareEncoder
    )


# Auto-register when module is imported
register_encoders()