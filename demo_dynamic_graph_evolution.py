"""
Demo script for Dynamic Graph Evolution mechanism.

This script demonstrates the dynamic graph evolution capabilities of the THEG constructor,
showing how graph structures can change over time while maintaining connectivity and stability.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

from models.core.data_structures import ModelConfig, EdgeType
from models.enhanced.theg.theg_constructor import THEGConstructor
from models.enhanced.theg.dynamic_graph_evolution import DynamicGraphEvolution


def create_sample_data(batch_size: int = 2, 
                      num_time_steps: int = 5, 
                      num_nodes: int = 6,
                      hidden_dim: int = 32) -> Dict:
    """
    Create sample temporal graph data for demonstration.
    
    Args:
        batch_size: Number of batches
        num_time_steps: Number of time steps
        num_nodes: Number of nodes
        hidden_dim: Hidden dimension
        
    Returns:
        Dictionary with sample data
    """
    # Create node embeddings with temporal evolution
    node_embeddings = torch.randn(batch_size, num_time_steps, num_nodes, hidden_dim)
    
    # Add temporal patterns to make evolution more interesting
    for t in range(1, num_time_steps):
        # Nodes evolve over time with some correlation
        node_embeddings[:, t] = 0.7 * node_embeddings[:, t-1] + 0.3 * node_embeddings[:, t]
    
    # Create timestamps
    timestamps = torch.arange(num_time_steps).float().unsqueeze(0).expand(batch_size, num_time_steps)
    
    # Create spatial adjacency matrix (ring topology with some additional connections)
    adjacency_matrix = torch.zeros(num_nodes, num_nodes)
    for i in range(num_nodes):
        # Ring connections
        adjacency_matrix[i, (i + 1) % num_nodes] = 1.0
        adjacency_matrix[(i + 1) % num_nodes, i] = 1.0
        
        # Some additional connections for more interesting topology
        if i < num_nodes - 2:
            adjacency_matrix[i, i + 2] = 0.5
            adjacency_matrix[i + 2, i] = 0.5
    
    return {
        'node_embeddings': node_embeddings,
        'adjacency_matrix': adjacency_matrix,
        'timestamps': timestamps,
        'batch_size': batch_size,
        'num_time_steps': num_time_steps,
        'num_nodes': num_nodes
    }


def visualize_graph_evolution(edge_indices: List[torch.Tensor], 
                            edge_weights: List[torch.Tensor],
                            num_nodes: int,
                            titles: List[str]) -> None:
    """
    Visualize graph evolution over time.
    
    Args:
        edge_indices: List of edge index tensors
        edge_weights: List of edge weight tensors  
        num_nodes: Number of nodes
        titles: Titles for each graph
    """
    num_graphs = len(edge_indices)
    fig, axes = plt.subplots(1, num_graphs, figsize=(5 * num_graphs, 4))
    
    if num_graphs == 1:
        axes = [axes]
    
    for i, (edge_index, edge_weight, title) in enumerate(zip(edge_indices, edge_weights, titles)):
        ax = axes[i]
        
        # Create NetworkX graph
        G = nx.Graph()
        G.add_nodes_from(range(num_nodes))
        
        # Add edges with weights
        if edge_index.shape[1] > 0:
            # Filter edges to only show within first time step of first batch
            valid_edges = []
            valid_weights = []
            
            for j in range(edge_index.shape[1]):
                src, tgt = edge_index[:, j].tolist()
                # Only show edges within first time step (nodes 0 to num_nodes-1)
                if src < num_nodes and tgt < num_nodes:
                    valid_edges.append((src, tgt))
                    valid_weights.append(edge_weight[j].item())
            
            if valid_edges:
                G.add_weighted_edges_from([(src, tgt, w) for (src, tgt), w in zip(valid_edges, valid_weights)])
        
        # Draw graph
        pos = nx.circular_layout(G)
        
        # Draw nodes
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color='lightblue', 
                              node_size=500, alpha=0.8)
        
        # Draw edges with thickness proportional to weight
        if G.edges():
            edges = G.edges()
            weights = [G[u][v]['weight'] for u, v in edges]
            max_weight = max(weights) if weights else 1.0
            
            nx.draw_networkx_edges(G, pos, ax=ax, 
                                 width=[3 * w / max_weight for w in weights],
                                 alpha=0.6, edge_color='gray')
        
        # Draw labels
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=10)
        
        ax.set_title(title)
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()


def analyze_evolution_statistics(stats_list: List[Dict]) -> None:
    """
    Analyze and display evolution statistics.
    
    Args:
        stats_list: List of statistics dictionaries
    """
    print("\n" + "="*60)
    print("DYNAMIC GRAPH EVOLUTION ANALYSIS")
    print("="*60)
    
    for i, stats in enumerate(stats_list):
        evolution_stats = stats['dynamic_evolution']['statistics']
        
        print(f"\nIteration {i+1}:")
        print(f"  Edges Added: {evolution_stats['edges_added']}")
        print(f"  Edges Removed: {evolution_stats['edges_removed']}")
        print(f"  Average Weight: {evolution_stats['avg_decay']:.4f}")
        print(f"  Evolution Temperature: {evolution_stats['evolution_temperature']:.4f}")
        print(f"  Connectivity Weight: {evolution_stats['connectivity_weight']:.4f}")
        print(f"  Total Iterations: {evolution_stats['iterations']}")


def demonstrate_evolution_control():
    """Demonstrate evolution control mechanisms."""
    print("\n" + "="*60)
    print("EVOLUTION CONTROL DEMONSTRATION")
    print("="*60)
    
    config = ModelConfig(
        input_dim=10,
        hidden_dim=32,
        temporal_decay=0.8,
        gate_threshold=0.3
    )
    
    constructor = THEGConstructor(config)
    data = create_sample_data(batch_size=1, num_time_steps=4, num_nodes=5, hidden_dim=32)
    
    print("\n1. Testing Evolution Enable/Disable:")
    
    # Test with evolution disabled
    constructor.enable_dynamic_evolution(False)
    edge_index_1, _, _ = constructor(
        data['node_embeddings'], data['adjacency_matrix'], data['timestamps']
    )
    print(f"   Evolution Disabled - Edges: {edge_index_1.shape[1]}")
    
    # Test with evolution enabled
    constructor.enable_dynamic_evolution(True)
    edge_index_2, _, _ = constructor(
        data['node_embeddings'], data['adjacency_matrix'], data['timestamps']
    )
    print(f"   Evolution Enabled - Edges: {edge_index_2.shape[1]}")
    
    print("\n2. Testing Evolution Frequency:")
    
    # Test different frequencies
    for freq in [1, 2, 5]:
        constructor.set_evolution_frequency(freq)
        constructor._evolution_counter = 0  # Reset counter
        
        edges_per_call = []
        for call in range(10):
            edge_index, _, _ = constructor(
                data['node_embeddings'], data['adjacency_matrix'], data['timestamps']
            )
            edges_per_call.append(edge_index.shape[1])
        
        print(f"   Frequency {freq}: Avg edges = {np.mean(edges_per_call):.1f}")


def main():
    """Main demonstration function."""
    print("Dynamic Graph Evolution Demonstration")
    print("====================================")
    
    # Create configuration
    config = ModelConfig(
        input_dim=10,
        hidden_dim=32,
        temporal_decay=0.9,
        gate_threshold=0.4,
        max_temporal_distance=2
    )
    
    print(f"\nConfiguration:")
    print(f"  Hidden Dim: {config.hidden_dim}")
    print(f"  Temporal Decay: {config.temporal_decay}")
    print(f"  Gate Threshold: {config.gate_threshold}")
    
    # Create THEG constructor with dynamic evolution
    constructor = THEGConstructor(config)
    constructor.train()  # Set to training mode for evolution
    
    # Create sample data
    data = create_sample_data(batch_size=1, num_time_steps=4, num_nodes=6, hidden_dim=32)
    
    print(f"\nData:")
    print(f"  Batch Size: {data['batch_size']}")
    print(f"  Time Steps: {data['num_time_steps']}")
    print(f"  Nodes: {data['num_nodes']}")
    print(f"  Adjacency Matrix Density: {torch.sum(data['adjacency_matrix'] > 0).item() / (data['num_nodes'] ** 2):.2f}")
    
    # Demonstrate evolution over multiple iterations
    print(f"\n" + "="*60)
    print("GRAPH EVOLUTION OVER TIME")
    print("="*60)
    
    edge_indices = []
    edge_weights = []
    stats_list = []
    titles = []
    
    # Initial graph (no evolution)
    constructor.enable_dynamic_evolution(False)
    edge_index, edge_attr, edge_type = constructor(
        data['node_embeddings'], data['adjacency_matrix'], data['timestamps']
    )
    
    edge_indices.append(edge_index.clone())
    edge_weights.append(torch.ones(edge_index.shape[1]))  # Uniform weights for visualization
    titles.append("Initial Graph")
    
    print(f"Initial Graph: {edge_index.shape[1]} edges")
    
    # Enable evolution and run multiple iterations
    constructor.enable_dynamic_evolution(True)
    constructor.set_evolution_frequency(1)
    
    for iteration in range(3):
        edge_index, edge_attr, edge_type = constructor(
            data['node_embeddings'], data['adjacency_matrix'], data['timestamps']
        )
        
        stats = constructor.get_statistics()
        
        edge_indices.append(edge_index.clone())
        edge_weights.append(torch.ones(edge_index.shape[1]))  # Uniform weights for visualization
        titles.append(f"After Evolution {iteration + 1}")
        stats_list.append(stats)
        
        print(f"After Evolution {iteration + 1}: {edge_index.shape[1]} edges")
    
    # Visualize evolution
    print(f"\nVisualizing graph evolution...")
    try:
        visualize_graph_evolution(edge_indices, edge_weights, data['num_nodes'], titles)
    except Exception as e:
        print(f"Visualization failed: {e}")
        print("(This is normal if matplotlib/networkx are not available)")
    
    # Analyze statistics
    if stats_list:
        analyze_evolution_statistics(stats_list)
    
    # Demonstrate evolution control
    demonstrate_evolution_control()
    
    # Test standalone dynamic evolution module
    print(f"\n" + "="*60)
    print("STANDALONE EVOLUTION MODULE TEST")
    print("="*60)
    
    evolution_module = DynamicGraphEvolution(config)
    
    # Create simple test data
    B, T, N, D = 1, 3, 4, 32
    node_embeddings = torch.randn(B, T, N, D)
    
    # Create some initial edges
    edge_list = []
    for t in range(T - 1):
        for n in range(N):
            # Self-temporal edges
            src = t * N + n
            tgt = (t + 1) * N + n
            edge_list.append([src, tgt])
    
    edge_index = torch.tensor(edge_list, dtype=torch.long).t()
    edge_weights = torch.rand(edge_index.shape[1])
    edge_types = torch.full((edge_index.shape[1],), EdgeType.SELF_TEMPORAL.value, dtype=torch.long)
    
    adjacency_matrix = torch.eye(N)
    timestamps = torch.arange(T).float().unsqueeze(0)
    
    print(f"Input: {edge_index.shape[1]} edges")
    
    # Apply evolution
    evolved_edge_index, evolved_edge_weights, evolved_edge_types = evolution_module(
        node_embeddings, edge_index, edge_weights, edge_types,
        adjacency_matrix, timestamps
    )
    
    print(f"Output: {evolved_edge_index.shape[1]} edges")
    
    # Show evolution statistics
    evolution_stats = evolution_module.get_statistics()
    print(f"\nEvolution Statistics:")
    for key, value in evolution_stats.items():
        print(f"  {key}: {value}")
    
    print(f"\n" + "="*60)
    print("DEMONSTRATION COMPLETE")
    print("="*60)
    
    print(f"\nKey Features Demonstrated:")
    print(f"  ✓ Dynamic graph structure changes over time")
    print(f"  ✓ Edge weight temporal decay updates")
    print(f"  ✓ Graph connectivity and stability maintenance")
    print(f"  ✓ Evolution control mechanisms (enable/disable, frequency)")
    print(f"  ✓ Statistics tracking and analysis")
    print(f"  ✓ Integration with THEG constructor")


if __name__ == "__main__":
    main()