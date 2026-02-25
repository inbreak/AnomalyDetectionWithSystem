"""
Hypothesis strategies for generating test data.

This module provides smart generators that create valid test data
for property-based testing of THeGraL-AD components.
"""

import torch
import numpy as np
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from typing import Tuple, Dict, List
from models.core.data_structures import NodeType, EdgeType, THEGData, ModelConfig, NodeInfo, TemporalEdge


# Basic data type strategies
@st.composite
def positive_integers(draw, min_value=1, max_value=100):
    """Generate positive integers."""
    return draw(st.integers(min_value=min_value, max_value=max_value))


@st.composite  
def probabilities(draw):
    """Generate probability values in [0, 1]."""
    return draw(st.floats(
        min_value=0.0, 
        max_value=1.0, 
        allow_nan=False, 
        allow_infinity=False,
        allow_subnormal=False
    ))


@st.composite
def timestamps(draw, num_steps, batch_size=1):
    """Generate monotonically increasing timestamps."""
    base_times = draw(arrays(
        dtype=np.float32,
        shape=(batch_size, num_steps),
        elements=st.floats(
            min_value=0.0, 
            max_value=100.0, 
            allow_nan=False, 
            allow_infinity=False,
            allow_subnormal=False,
            width=32
        )
    ))
    
    # Ensure monotonic increase within each batch
    for b in range(batch_size):
        base_times[b] = np.sort(base_times[b])
        
    return torch.from_numpy(base_times)


@st.composite
def node_info_strategy(draw):
    """Generate valid NodeInfo instances."""
    node_id = draw(st.integers(min_value=0, max_value=999))
    node_type = draw(st.sampled_from([NodeType.CONTINUOUS, NodeType.DISCRETE]))
    feature_dim = draw(positive_integers(min_value=1, max_value=50))
    temporal_weight = draw(probabilities())
    
    return NodeInfo(
        node_id=node_id,
        node_type=node_type,
        feature_dim=feature_dim,
        temporal_weight=temporal_weight
    )


@st.composite
def temporal_edge_strategy(draw, max_nodes=10):
    """Generate valid TemporalEdge instances."""
    source = draw(st.integers(min_value=0, max_value=max_nodes-1))
    target = draw(st.integers(min_value=0, max_value=max_nodes-1))
    edge_type = draw(st.sampled_from([EdgeType.SELF_TEMPORAL, EdgeType.NEIGHBOR_TEMPORAL, EdgeType.SPATIAL]))
    weight = draw(st.floats(
        min_value=0.0, 
        max_value=1.0, 
        allow_nan=False, 
        allow_infinity=False,
        allow_subnormal=False
    ))
    timestamp = draw(st.floats(
        min_value=0.0, 
        max_value=100.0, 
        allow_nan=False, 
        allow_infinity=False,
        allow_subnormal=False
    ))
    decay_factor = draw(probabilities())
    
    return TemporalEdge(
        source=source,
        target=target,
        edge_type=edge_type,
        weight=weight,
        timestamp=timestamp,
        decay_factor=decay_factor
    )


@st.composite
def model_config_strategy(draw):
    """Generate valid ModelConfig instances."""
    input_dim = draw(positive_integers(min_value=8, max_value=128))
    hidden_dim = draw(st.integers(min_value=32, max_value=256).filter(lambda x: x % 8 == 0))  # Divisible by heads
    num_heads = draw(st.sampled_from([4, 8, 16]))
    
    # Ensure hidden_dim is divisible by num_heads
    while hidden_dim % num_heads != 0:
        hidden_dim = draw(st.integers(min_value=32, max_value=256).filter(lambda x: x % num_heads == 0))
    
    return ModelConfig(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=draw(positive_integers(min_value=1, max_value=5)),
        num_heads=num_heads,
        continuous_dim=draw(positive_integers(min_value=16, max_value=64)),
        discrete_dim=draw(positive_integers(min_value=8, max_value=32)),
        temporal_decay=draw(probabilities()),
        gate_threshold=draw(probabilities()),
        max_temporal_distance=draw(positive_integers(min_value=1, max_value=5)),
        solver=draw(st.sampled_from(['dopri5', 'dopri8', 'euler', 'rk4'])),
        rtol=draw(st.floats(
            min_value=0.001, 
            max_value=0.01, 
            allow_nan=False, 
            allow_infinity=False,
            allow_subnormal=False
        )),
        atol=draw(st.floats(
            min_value=0.0001, 
            max_value=0.001, 
            allow_nan=False, 
            allow_infinity=False,
            allow_subnormal=False
        )),
        reconstruction_weight=draw(probabilities()),
        prediction_weight=draw(probabilities()),
        temporal_consistency_weight=draw(st.floats(
            min_value=0.0, 
            max_value=0.5, 
            allow_nan=False, 
            allow_infinity=False,
            allow_subnormal=False
        )),
        anomaly_percentile=draw(st.floats(
            min_value=90.0, 
            max_value=99.9, 
            allow_nan=False, 
            allow_infinity=False,
            allow_subnormal=False
        ))
    )


@st.composite
def tensor_4d_strategy(draw, min_batch=1, max_batch=4, min_time=2, max_time=10, 
                      min_nodes=2, max_nodes=20, min_features=4, max_features=32):
    """Generate 4D tensors for node features [B, T, N, F]."""
    batch_size = draw(st.integers(min_value=min_batch, max_value=max_batch))
    time_steps = draw(st.integers(min_value=min_time, max_value=max_time))
    num_nodes = draw(st.integers(min_value=min_nodes, max_value=max_nodes))
    num_features = draw(st.integers(min_value=min_features, max_value=max_features))
    
    # Generate tensor with reasonable values, avoiding subnormal floats
    tensor_data = draw(arrays(
        dtype=np.float32,
        shape=(batch_size, time_steps, num_nodes, num_features),
        elements=st.floats(
            min_value=-5.0, 
            max_value=5.0, 
            allow_nan=False, 
            allow_infinity=False,
            allow_subnormal=False,
            width=32
        )
    ))
    
    return torch.from_numpy(tensor_data)


@st.composite
def edge_data_strategy(draw, num_nodes, max_edges=None):
    """Generate edge data (edge_index, edge_attr, edge_type)."""
    if max_edges is None:
        max_edges = min(num_nodes * (num_nodes - 1), 100)  # Reasonable upper bound
        
    num_edges = draw(st.integers(min_value=0, max_value=max_edges))
    
    if num_edges == 0:
        # Empty graph case
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 4), dtype=torch.float32)  # 4D edge attributes
        edge_type = torch.zeros((0,), dtype=torch.long)
    else:
        # Generate valid edge indices
        sources = draw(arrays(
            dtype=np.int64,
            shape=(num_edges,),
            elements=st.integers(min_value=0, max_value=num_nodes-1)
        ))
        targets = draw(arrays(
            dtype=np.int64, 
            shape=(num_edges,),
            elements=st.integers(min_value=0, max_value=num_nodes-1)
        ))
        
        edge_index = torch.from_numpy(np.stack([sources, targets], axis=0))
        
        # Generate edge attributes
        edge_attr_data = draw(arrays(
            dtype=np.float32,
            shape=(num_edges, 4),
            elements=st.floats(
                min_value=0.0, 
                max_value=1.0, 
                allow_nan=False, 
                allow_infinity=False,
                allow_subnormal=False,
                width=32
            )
        ))
        edge_attr = torch.from_numpy(edge_attr_data)
        
        # Generate edge types (0: spatial, 1: self_temporal, 2: neighbor_temporal)
        edge_type_data = draw(arrays(
            dtype=np.int64,
            shape=(num_edges,),
            elements=st.integers(min_value=0, max_value=2)
        ))
        edge_type = torch.from_numpy(edge_type_data)
    
    return edge_index, edge_attr, edge_type


@st.composite
def theg_data_strategy(draw):
    """Generate valid THEGData instances."""
    # Generate dimensions
    batch_size = draw(st.integers(min_value=1, max_value=3))
    time_steps = draw(st.integers(min_value=2, max_value=8))
    num_nodes = draw(st.integers(min_value=2, max_value=15))
    num_features = draw(st.integers(min_value=4, max_value=20))
    
    # Generate node features
    node_features = draw(tensor_4d_strategy(
        min_batch=batch_size, max_batch=batch_size,
        min_time=time_steps, max_time=time_steps,
        min_nodes=num_nodes, max_nodes=num_nodes,
        min_features=num_features, max_features=num_features
    ))
    
    # Generate node types (0: continuous, 1: discrete)
    node_types_data = draw(arrays(
        dtype=np.int64,
        shape=(num_nodes,),
        elements=st.integers(min_value=0, max_value=1)
    ))
    node_types = torch.from_numpy(node_types_data)
    
    # Generate edge data
    edge_index, edge_attr, edge_type = draw(edge_data_strategy(num_nodes))
    
    # Generate timestamps
    timestamps_tensor = draw(timestamps(time_steps, batch_size))
    
    return THEGData(
        node_features=node_features,
        node_types=node_types,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_type=edge_type,
        timestamps=timestamps_tensor
    )


@st.composite
def heterogeneous_node_data_strategy(draw):
    """Generate node data with mixed continuous/discrete types."""
    batch_size = draw(st.integers(min_value=1, max_value=3))
    time_steps = draw(st.integers(min_value=2, max_value=8))
    num_nodes = draw(st.integers(min_value=4, max_value=20))  # Ensure we have both types
    num_features = draw(st.integers(min_value=8, max_value=32))
    
    # Generate node features
    node_features = draw(tensor_4d_strategy(
        min_batch=batch_size, max_batch=batch_size,
        min_time=time_steps, max_time=time_steps,
        min_nodes=num_nodes, max_nodes=num_nodes,
        min_features=num_features, max_features=num_features
    ))
    
    # Ensure we have both continuous and discrete nodes
    num_continuous = draw(st.integers(min_value=1, max_value=num_nodes-1))
    num_discrete = num_nodes - num_continuous
    
    # Create node type mask [N, 2] where [:, 0] = continuous, [:, 1] = discrete
    node_type_mask = torch.zeros(num_nodes, 2)
    node_type_mask[:num_continuous, 0] = 1.0  # First nodes are continuous
    node_type_mask[num_continuous:, 1] = 1.0  # Remaining nodes are discrete
    
    # Shuffle to randomize node type assignment
    perm = torch.randperm(num_nodes)
    node_type_mask = node_type_mask[perm]
    
    return node_features, node_type_mask


@st.composite
def temporal_graph_data_strategy(draw):
    """Generate temporal graph data for edge construction tests."""
    batch_size = draw(st.integers(min_value=1, max_value=2))
    time_steps = draw(st.integers(min_value=3, max_value=6))  # Need at least 3 for temporal edges
    num_nodes = draw(st.integers(min_value=3, max_value=10))
    hidden_dim = draw(st.integers(min_value=16, max_value=64))
    
    # Generate node embeddings
    embeddings_data = draw(arrays(
        dtype=np.float32,
        shape=(batch_size, time_steps, num_nodes, hidden_dim),
        elements=st.floats(
            min_value=-2.0, 
            max_value=2.0, 
            allow_nan=False, 
            allow_infinity=False,
            allow_subnormal=False,
            width=32
        )
    ))
    node_embeddings = torch.from_numpy(embeddings_data)
    
    # Generate adjacency matrix (symmetric)
    adj_data = draw(arrays(
        dtype=np.float32,
        shape=(num_nodes, num_nodes),
        elements=st.floats(
            min_value=0.0, 
            max_value=1.0, 
            allow_nan=False, 
            allow_infinity=False,
            allow_subnormal=False,
            width=32
        )
    ))
    # Make symmetric and zero diagonal
    adj_data = (adj_data + adj_data.T) / 2
    np.fill_diagonal(adj_data, 0)
    adjacency_matrix = torch.from_numpy(adj_data)
    
    # Generate timestamps
    timestamps_tensor = draw(timestamps(time_steps, batch_size))
    
    return node_embeddings, adjacency_matrix, timestamps_tensor


@st.composite
def anomaly_scores_strategy(draw, min_samples=10, max_samples=1000):
    """Generate anomaly scores for threshold testing."""
    num_samples = draw(st.integers(min_value=min_samples, max_value=max_samples))
    
    # Generate scores with some structure (normal + anomalies)
    normal_scores = draw(arrays(
        dtype=np.float32,
        shape=(int(num_samples * 0.9),),
        elements=st.floats(
            min_value=0.0, 
            max_value=1.0, 
            allow_nan=False, 
            allow_infinity=False,
            allow_subnormal=False,
            width=32
        )
    ))
    
    anomaly_scores = draw(arrays(
        dtype=np.float32,
        shape=(int(num_samples * 0.1),),
        elements=st.floats(
            min_value=1.0, 
            max_value=5.0, 
            allow_nan=False, 
            allow_infinity=False,
            allow_subnormal=False,
            width=32
        )
    ))
    
    all_scores = np.concatenate([normal_scores, anomaly_scores])
    np.random.shuffle(all_scores)
    
    return torch.from_numpy(all_scores)


# Constraint helpers for property tests
def assume_valid_tensor_shapes(*tensors):
    """Assume all tensors have valid shapes (no zero dimensions)."""
    from hypothesis import assume
    for tensor in tensors:
        assume(all(dim > 0 for dim in tensor.shape))
        assume(not torch.isnan(tensor).any())
        assume(not torch.isinf(tensor).any())


def assume_valid_graph_data(edge_index, num_nodes):
    """Assume edge indices are valid for the given number of nodes."""
    from hypothesis import assume
    if edge_index.numel() > 0:
        assume(edge_index.min() >= 0)
        assume(edge_index.max() < num_nodes)


def assume_temporal_consistency(timestamps):
    """Assume timestamps are monotonically increasing."""
    from hypothesis import assume
    for b in range(timestamps.shape[0]):
        time_seq = timestamps[b]
        assume(torch.all(time_seq[1:] >= time_seq[:-1]))  # Non-decreasing