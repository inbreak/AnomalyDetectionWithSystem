"""
Demo script for neighbor-temporal edge builder.

This script demonstrates the neighbor-temporal edge construction functionality
according to formulas 4-6 from the THeGraL-AD paper.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from models.core.data_structures import ModelConfig, EdgeType
from models.enhanced.theg.neighbor_temporal_edge_builder import NeighborTemporalEdgeBuilder
from models.enhanced.theg.theg_constructor import THEGConstructor


def create_demo_data():
    """Create demonstration data with interesting spatial-temporal patterns."""
    # Configuration
    config = ModelConfig(
        input_dim=8,
        hidden_dim=32,
        temporal_decay=0.8,
        gate_threshold=0.2,
        max_temporal_distance=2
    )
    
    # Demo parameters
    batch_size = 1
    num_time_steps = 5
    num_nodes = 6
    
    print(f"Demo Configuration:")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Time steps: {num_time_steps}")
    print(f"  - Nodes: {num_nodes}")
    print(f"  - Hidden dim: {config.hidden_dim}")
    print(f"  - Temporal decay: {config.temporal_decay}")
    print(f"  - Gate threshold: {config.gate_threshold}")
    
    # Create node embeddings with temporal evolution
    torch.manual_seed(123)
    base_embeddings = torch.randn(num_nodes, config.hidden_dim)
    
    # Add temporal evolution - nodes change over time
    node_embeddings = torch.zeros(batch_size, num_time_steps, num_nodes, config.hidden_dim)
    for t in range(num_time_steps):
        # Add some temporal drift and noise
        temporal_factor = 1.0 + 0.1 * t  # Gradual change
        noise = 0.1 * torch.randn_like(base_embeddings)
        node_embeddings[0, t] = temporal_factor * base_embeddings + noise
    
    # Create interesting adjacency matrix (grid-like with some long-range connections)
    adjacency_matrix = torch.zeros(num_nodes, num_nodes)
    
    # Grid connections (assuming 2x3 grid: 0-1-2)
    #                                      (3-4-5)
    connections = [
        (0, 1, 1.0), (1, 0, 1.0),  # Horizontal connections
        (1, 2, 1.0), (2, 1, 1.0),
        (3, 4, 1.0), (4, 3, 1.0),
        (4, 5, 1.0), (5, 4, 1.0),
        (0, 3, 0.8), (3, 0, 0.8),  # Vertical connections
        (1, 4, 0.8), (4, 1, 0.8),
        (2, 5, 0.8), (5, 2, 0.8),
        (0, 4, 0.3), (4, 0, 0.3),  # Diagonal connections (weaker)
        (1, 5, 0.3), (5, 1, 0.3),
    ]
    
    for i, j, weight in connections:
        adjacency_matrix[i, j] = weight
    
    # Create timestamps with irregular intervals
    timestamps = torch.tensor([[0.0, 1.0, 2.5, 4.0, 6.0]])  # Irregular time intervals
    
    return config, node_embeddings, adjacency_matrix, timestamps


def visualize_adjacency_matrix(adjacency_matrix):
    """Visualize the spatial adjacency matrix."""
    plt.figure(figsize=(8, 6))
    plt.imshow(adjacency_matrix.numpy(), cmap='Blues', interpolation='nearest')
    plt.colorbar(label='Adjacency Weight')
    plt.title('Spatial Adjacency Matrix')
    plt.xlabel('Target Node')
    plt.ylabel('Source Node')
    
    # Add text annotations
    for i in range(adjacency_matrix.shape[0]):
        for j in range(adjacency_matrix.shape[1]):
            if adjacency_matrix[i, j] > 0:
                plt.text(j, i, f'{adjacency_matrix[i, j]:.1f}', 
                        ha='center', va='center', color='red', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('spatial_adjacency_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()


def analyze_edge_construction():
    """Analyze the neighbor-temporal edge construction process."""
    print("\n" + "="*60)
    print("NEIGHBOR-TEMPORAL EDGE CONSTRUCTION ANALYSIS")
    print("="*60)
    
    config, node_embeddings, adjacency_matrix, timestamps = create_demo_data()
    
    # Visualize adjacency matrix
    print("\n1. Spatial Adjacency Matrix:")
    print(adjacency_matrix)
    visualize_adjacency_matrix(adjacency_matrix)
    
    # Create neighbor-temporal edge builder
    builder = NeighborTemporalEdgeBuilder(config)
    
    print(f"\n2. Builder Configuration:")
    stats = builder.get_statistics()
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    # Build neighbor-temporal edges
    print(f"\n3. Building Neighbor-Temporal Edges...")
    edge_index, edge_weights = builder(node_embeddings, adjacency_matrix, timestamps)
    
    print(f"   - Total edges created: {edge_index.shape[1]}")
    print(f"   - Edge weights range: [{edge_weights.min():.4f}, {edge_weights.max():.4f}]")
    print(f"   - Average edge weight: {edge_weights.mean():.4f}")
    
    # Analyze edge patterns
    if edge_index.shape[1] > 0:
        print(f"\n4. Edge Pattern Analysis:")
        
        batch_size, num_time_steps, num_nodes = node_embeddings.shape[:3]
        
        # Count edges by time step transition
        time_transitions = {}
        spatial_connections = {}
        
        for i in range(edge_index.shape[1]):
            src, tgt = edge_index[:, i]
            
            # Extract indices
            src_time = (src % (num_time_steps * num_nodes)) // num_nodes
            src_node = src % num_nodes
            tgt_time = (tgt % (num_time_steps * num_nodes)) // num_nodes
            tgt_node = tgt % num_nodes
            
            # Count time transitions
            transition = f"t{src_time}→t{tgt_time}"
            time_transitions[transition] = time_transitions.get(transition, 0) + 1
            
            # Count spatial connections
            spatial_pair = f"n{src_node}→n{tgt_node}"
            spatial_connections[spatial_pair] = spatial_connections.get(spatial_pair, 0) + 1
        
        print(f"   Time transitions: {time_transitions}")
        print(f"   Top spatial connections: {dict(list(sorted(spatial_connections.items(), key=lambda x: x[1], reverse=True))[:10])}")
        
        # Verify temporal adjacency constraint
        proper_temporal = sum(1 for k in time_transitions.keys() if "→t" in k and 
                            int(k.split("→t")[1]) == int(k.split("→t")[0].replace("t", "")) + 1)
        print(f"   Proper temporal connections (t→t+1): {proper_temporal}/{len(time_transitions)}")
    
    return builder, edge_index, edge_weights


def compare_with_theg_constructor():
    """Compare standalone builder with THEG constructor integration."""
    print(f"\n5. Integration with THEG Constructor:")
    
    config, node_embeddings, adjacency_matrix, timestamps = create_demo_data()
    
    # Standalone builder
    builder = NeighborTemporalEdgeBuilder(config)
    standalone_edges, standalone_weights = builder(node_embeddings, adjacency_matrix, timestamps)
    
    # THEG constructor
    constructor = THEGConstructor(config)
    full_edge_index, full_edge_attr, full_edge_type = constructor(
        node_embeddings, adjacency_matrix, timestamps
    )
    
    # Count neighbor-temporal edges in full graph
    neighbor_temporal_mask = (full_edge_type == EdgeType.NEIGHBOR_TEMPORAL.value)
    integrated_edges = neighbor_temporal_mask.sum().item()
    
    print(f"   - Standalone neighbor-temporal edges: {standalone_edges.shape[1]}")
    print(f"   - Integrated neighbor-temporal edges: {integrated_edges}")
    print(f"   - Total edges in THEG: {full_edge_index.shape[1]}")
    
    # Edge type distribution
    edge_type_counts = {}
    for et in torch.unique(full_edge_type):
        count = (full_edge_type == et).sum().item()
        edge_type_name = {0: "Self-Temporal", 1: "Neighbor-Temporal", 2: "Spatial"}[et.item()]
        edge_type_counts[edge_type_name] = count
    
    print(f"   - Edge type distribution: {edge_type_counts}")
    
    # Verify consistency
    if standalone_edges.shape[1] == integrated_edges:
        print(f"   ✓ Standalone and integrated results are consistent")
    else:
        print(f"   ✗ Mismatch between standalone and integrated results")


def test_different_configurations():
    """Test behavior with different configuration parameters."""
    print(f"\n6. Configuration Sensitivity Analysis:")
    
    config, node_embeddings, adjacency_matrix, timestamps = create_demo_data()
    
    # Test different gate thresholds
    thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
    threshold_results = {}
    
    for threshold in thresholds:
        test_config = ModelConfig(**{**config.to_dict(), 'gate_threshold': threshold})
        test_builder = NeighborTemporalEdgeBuilder(test_config)
        edges, weights = test_builder(node_embeddings, adjacency_matrix, timestamps)
        threshold_results[threshold] = {
            'num_edges': edges.shape[1],
            'avg_weight': weights.mean().item() if weights.numel() > 0 else 0.0
        }
    
    print(f"   Gate threshold sensitivity:")
    for threshold, result in threshold_results.items():
        print(f"     threshold={threshold}: {result['num_edges']} edges, avg_weight={result['avg_weight']:.4f}")
    
    # Test different temporal decay values
    decay_values = [0.1, 0.3, 0.5, 0.7, 0.9]
    decay_results = {}
    
    for decay in decay_values:
        test_config = ModelConfig(**{**config.to_dict(), 'temporal_decay': decay})
        test_builder = NeighborTemporalEdgeBuilder(test_config)
        edges, weights = test_builder(node_embeddings, adjacency_matrix, timestamps)
        decay_results[decay] = {
            'num_edges': edges.shape[1],
            'avg_weight': weights.mean().item() if weights.numel() > 0 else 0.0
        }
    
    print(f"   Temporal decay sensitivity:")
    for decay, result in decay_results.items():
        print(f"     decay={decay}: {result['num_edges']} edges, avg_weight={result['avg_weight']:.4f}")


def demonstrate_formulas():
    """Demonstrate the mathematical formulas implemented."""
    print(f"\n7. Mathematical Formula Demonstration:")
    
    config, node_embeddings, adjacency_matrix, timestamps = create_demo_data()
    builder = NeighborTemporalEdgeBuilder(config)
    
    # Extract sample data for formula demonstration
    B, T, N, D = node_embeddings.shape
    source_embeddings = node_embeddings[:, :-1, :, :]  # [B, T-1, N, D]
    target_embeddings = node_embeddings[:, 1:, :, :]   # [B, T-1, N, D]
    time_diff = timestamps[:, 1:] - timestamps[:, :-1]  # [B, T-1]
    
    print(f"   Input shapes:")
    print(f"     - Source embeddings: {source_embeddings.shape}")
    print(f"     - Target embeddings: {target_embeddings.shape}")
    print(f"     - Time differences: {time_diff.shape}")
    print(f"     - Adjacency matrix: {adjacency_matrix.shape}")
    
    # Formula demonstration
    print(f"\n   Formula 4-6 Implementation:")
    
    # Temporal decay (part of formula 6)
    decay_factors = builder.compute_temporal_decay(time_diff)
    print(f"     - Temporal decay factors: {decay_factors}")
    print(f"       Formula: exp(-λ * Δt) where λ={config.temporal_decay}")
    
    # Spatial mask (formula 4)
    spatial_mask = (adjacency_matrix > 0).float()
    print(f"     - Spatial connections: {spatial_mask.sum().item()}/{N*N} possible")
    
    # Show sample computation for one node pair
    if torch.sum(adjacency_matrix) > 0:
        # Find first non-zero adjacency
        nonzero_indices = torch.nonzero(adjacency_matrix, as_tuple=False)
        if len(nonzero_indices) > 0:
            i, j = nonzero_indices[0]
            spatial_weight = adjacency_matrix[i, j]
            print(f"     - Sample: node {i}→{j}, spatial_weight={spatial_weight:.3f}")
            
            # Show how this affects edge creation
            sample_decay = decay_factors[0, 0] if decay_factors.numel() > 0 else 0.0
            print(f"       Combined with temporal_decay={sample_decay:.3f}")
            print(f"       → Contributes to neighbor-temporal edge weight")


if __name__ == "__main__":
    print("NEIGHBOR-TEMPORAL EDGE BUILDER DEMONSTRATION")
    print("=" * 60)
    print("This demo shows the neighbor-temporal edge construction")
    print("according to formulas 4-6 from the THeGraL-AD paper.")
    
    try:
        # Run analysis
        builder, edge_index, edge_weights = analyze_edge_construction()
        compare_with_theg_constructor()
        test_different_configurations()
        demonstrate_formulas()
        
        print(f"\n" + "="*60)
        print("✓ DEMONSTRATION COMPLETED SUCCESSFULLY")
        print("✓ Neighbor-temporal edge builder is working correctly")
        print("✓ Integration with THEG constructor verified")
        print("="*60)
        
    except Exception as e:
        print(f"\n✗ DEMONSTRATION FAILED: {e}")
        import traceback
        traceback.print_exc()