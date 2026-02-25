"""
Demonstration of the True Heterogeneous Node Encoder.

This script demonstrates the key features and capabilities of the new
heterogeneous node encoding system that addresses the paper requirements.
"""

import torch
import numpy as np
from models.core.data_structures import ModelConfig, NodeTypeRegistry, NodeType
from models.encoders import HeterogeneousNodeEncoder, NodeTypeAwareEncoder


def demonstrate_basic_functionality():
    """Demonstrate basic heterogeneous encoding functionality."""
    print("=== Basic Heterogeneous Encoding Demonstration ===")
    
    # Configuration
    config = ModelConfig(
        input_dim=20,
        hidden_dim=64,
        num_heads=8,
        node_type_embedding_dim=32
    )
    
    # Create encoder
    encoder = HeterogeneousNodeEncoder(config)
    
    # Sample data: 2 batches, 5 time steps, 8 nodes, 20 features
    B, T, N, F = 2, 5, 8, 20
    x = torch.randn(B, T, N, F)
    
    # Define node types: first 4 nodes are continuous, last 4 are discrete
    node_type_mask = torch.zeros(N, 2)
    node_type_mask[:4, 0] = 1.0  # Continuous nodes
    node_type_mask[4:, 1] = 1.0  # Discrete nodes
    
    print(f"Input shape: {x.shape}")
    print(f"Node type mask shape: {node_type_mask.shape}")
    print(f"Continuous nodes: {torch.where(node_type_mask[:, 0] == 1)[0].tolist()}")
    print(f"Discrete nodes: {torch.where(node_type_mask[:, 1] == 1)[0].tolist()}")
    
    # Encode
    encoded = encoder(x, node_type_mask)
    
    print(f"Output shape: {encoded.shape}")
    print(f"Output dimension: {encoder.get_output_dim()}")
    
    # Verify different processing for different node types
    continuous_output = encoded[:, :, :4, :].mean()
    discrete_output = encoded[:, :, 4:, :].mean()
    
    print(f"Average continuous node encoding: {continuous_output:.4f}")
    print(f"Average discrete node encoding: {discrete_output:.4f}")
    print(f"Encodings are different: {not torch.allclose(continuous_output, discrete_output, atol=1e-3)}")
    
    return encoder, encoded


def demonstrate_node_type_registry():
    """Demonstrate integration with NodeTypeRegistry."""
    print("\n=== NodeTypeRegistry Integration Demonstration ===")
    
    # Create registry
    num_nodes = 6
    registry = NodeTypeRegistry(num_nodes=num_nodes, embedding_dim=32)
    
    # Register nodes with different types
    registry.register_node(0, NodeType.CONTINUOUS)
    registry.register_node(1, NodeType.CONTINUOUS)
    registry.register_node(2, NodeType.DISCRETE)
    registry.register_node(3, NodeType.DISCRETE)
    registry.register_node(4, NodeType.CONTINUOUS)
    registry.register_node(5, NodeType.DISCRETE)
    
    print("Node type assignments:")
    for i in range(num_nodes):
        node_type = registry.get_node_type(i)
        print(f"  Node {i}: {node_type.value}")
    
    # Create encoder and data
    config = ModelConfig(input_dim=15, hidden_dim=48, num_heads=6)
    encoder = HeterogeneousNodeEncoder(config)
    
    x = torch.randn(1, 3, num_nodes, 15)
    
    # Encode using registry
    encoded = encoder.encode_with_registry(x, registry)
    
    print(f"Encoded shape: {encoded.shape}")
    
    # Show type mask from registry
    device = x.device
    type_mask = registry.get_type_mask(device)
    print(f"Type mask from registry:\n{type_mask}")
    
    return registry, encoded


def demonstrate_type_preservation():
    """Demonstrate that node type information is preserved throughout processing."""
    print("\n=== Node Type Preservation Demonstration ===")
    
    config = ModelConfig(input_dim=12, hidden_dim=36, num_heads=4)
    encoder = HeterogeneousNodeEncoder(config)
    
    # Create identical input features for all nodes
    B, T, N, F = 1, 2, 6, 12
    identical_features = torch.ones(B, T, N, F)  # All nodes have same features
    
    # Test with all continuous nodes
    mask_all_continuous = torch.zeros(N, 2)
    mask_all_continuous[:, 0] = 1.0
    
    # Test with all discrete nodes
    mask_all_discrete = torch.zeros(N, 2)
    mask_all_discrete[:, 1] = 1.0
    
    # Test with mixed nodes
    mask_mixed = torch.zeros(N, 2)
    mask_mixed[:3, 0] = 1.0  # First half continuous
    mask_mixed[3:, 1] = 1.0  # Second half discrete
    
    # Encode with different type configurations
    output_continuous = encoder(identical_features, mask_all_continuous)
    output_discrete = encoder(identical_features, mask_all_discrete)
    output_mixed = encoder(identical_features, mask_mixed)
    
    print("Results with identical input features but different node types:")
    print(f"All continuous mean: {output_continuous.mean():.4f}")
    print(f"All discrete mean: {output_discrete.mean():.4f}")
    print(f"Mixed types mean: {output_mixed.mean():.4f}")
    
    # Verify they produce different outputs
    continuous_vs_discrete = not torch.allclose(output_continuous, output_discrete, atol=1e-3)
    continuous_vs_mixed = not torch.allclose(output_continuous, output_mixed, atol=1e-3)
    discrete_vs_mixed = not torch.allclose(output_discrete, output_mixed, atol=1e-3)
    
    print(f"Continuous vs Discrete different: {continuous_vs_discrete}")
    print(f"Continuous vs Mixed different: {continuous_vs_mixed}")
    print(f"Discrete vs Mixed different: {discrete_vs_mixed}")
    
    return output_continuous, output_discrete, output_mixed


def demonstrate_advanced_encoder():
    """Demonstrate the advanced NodeTypeAwareEncoder with type inference."""
    print("\n=== Advanced NodeTypeAwareEncoder Demonstration ===")
    
    config = ModelConfig(
        input_dim=16,
        hidden_dim=64,
        num_heads=8,
        attention_dropout=0.1
    )
    
    encoder = NodeTypeAwareEncoder(config)
    
    # Create data with different characteristics
    B, T, N, F = 1, 4, 8, 16
    
    # Create data that should be inferred as continuous (smooth, varying values)
    continuous_data = torch.randn(B, T, 4, F) * 0.5
    
    # Create data that should be inferred as discrete (more binary-like values)
    discrete_data = torch.randint(0, 2, (B, T, 4, F)).float()
    
    # Combine the data
    x = torch.cat([continuous_data, discrete_data], dim=2)
    
    print(f"Input data shape: {x.shape}")
    print(f"First 4 nodes (should be continuous): mean={continuous_data.mean():.4f}, std={continuous_data.std():.4f}")
    print(f"Last 4 nodes (should be discrete): mean={discrete_data.mean():.4f}, std={discrete_data.std():.4f}")
    
    # Test type inference
    inferred_types = encoder.infer_node_types(x)
    print(f"Inferred type probabilities:\n{inferred_types}")
    
    # Encode without explicit type mask (using inference)
    output_inferred = encoder(x, node_type_mask=None)
    
    # Encode with explicit type mask
    explicit_mask = torch.zeros(N, 2)
    explicit_mask[:4, 0] = 1.0  # First 4 continuous
    explicit_mask[4:, 1] = 1.0  # Last 4 discrete
    
    output_explicit = encoder(x, node_type_mask=explicit_mask)
    
    print(f"Output with inferred types shape: {output_inferred.shape}")
    print(f"Output with explicit types shape: {output_explicit.shape}")
    
    # Compare outputs
    similarity = torch.cosine_similarity(
        output_inferred.flatten(), 
        output_explicit.flatten(), 
        dim=0
    )
    print(f"Cosine similarity between inferred and explicit: {similarity:.4f}")
    
    return encoder, output_inferred, output_explicit


def demonstrate_learnable_embeddings():
    """Demonstrate the learnable type embeddings."""
    print("\n=== Learnable Type Embeddings Demonstration ===")
    
    config = ModelConfig(input_dim=10, hidden_dim=32, num_heads=4)
    encoder = HeterogeneousNodeEncoder(config)
    
    # Get initial embeddings
    initial_embeddings = encoder.get_node_type_embeddings()
    print(f"Initial type embeddings shape: {initial_embeddings.shape}")
    print(f"Continuous type embedding (first 5 dims): {initial_embeddings[0, :5]}")
    print(f"Discrete type embedding (first 5 dims): {initial_embeddings[1, :5]}")
    
    # Simulate some training by doing a forward pass and backward pass
    x = torch.randn(2, 3, 4, 10)
    node_type_mask = torch.zeros(4, 2)
    node_type_mask[:2, 0] = 1.0
    node_type_mask[2:, 1] = 1.0
    
    # Forward pass
    output = encoder(x, node_type_mask)
    
    # Simulate loss and backward pass
    loss = output.sum()
    loss.backward()
    
    print(f"Gradients computed for type embeddings: {encoder.type_embeddings.grad is not None}")
    
    # Show that embeddings are learnable parameters
    print(f"Type embeddings require grad: {encoder.type_embeddings.requires_grad}")
    
    return initial_embeddings


def main():
    """Run all demonstrations."""
    print("True Heterogeneous Node Encoder Demonstration")
    print("=" * 50)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    try:
        # Run demonstrations
        demonstrate_basic_functionality()
        demonstrate_node_type_registry()
        demonstrate_type_preservation()
        demonstrate_advanced_encoder()
        demonstrate_learnable_embeddings()
        
        print("\n" + "=" * 50)
        print("All demonstrations completed successfully!")
        print("\nKey Features Demonstrated:")
        print("✓ Separate encoding pathways for continuous and discrete nodes")
        print("✓ Node type-aware embedding layers with learnable transformations")
        print("✓ NodeTypeRegistry integration for managing node type information")
        print("✓ Type information preservation throughout forward pass")
        print("✓ Advanced encoder with automatic type inference")
        print("✓ Learnable type embeddings that adapt during training")
        
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()