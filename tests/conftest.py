"""
Pytest configuration and fixtures for THeGraL-AD model tests.

This module provides common fixtures and configuration for both
unit tests and property-based tests.
"""

import pytest
import torch
import numpy as np
from hypothesis import settings, Verbosity

# Configure Hypothesis settings
settings.register_profile("default", max_examples=100, deadline=None)
settings.register_profile("fast", max_examples=10, deadline=None)
settings.register_profile("thorough", max_examples=1000, deadline=None, verbosity=Verbosity.verbose)

# Load the default profile
settings.load_profile("default")


@pytest.fixture(scope="session")
def device():
    """Provide a device for testing (CPU or GPU if available)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def cpu_device():
    """Provide CPU device for tests that specifically need CPU."""
    return torch.device("cpu")


@pytest.fixture
def random_seed():
    """Set random seed for reproducible tests."""
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    return seed


@pytest.fixture
def small_theg_data(device):
    """Provide small THEGData instance for testing."""
    from models.core.data_structures import THEGData
    
    B, T, N, F = 2, 3, 4, 8
    
    return THEGData(
        node_features=torch.randn(B, T, N, F, device=device),
        node_types=torch.randint(0, 2, (N,), device=device),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long, device=device),
        edge_attr=torch.randn(3, 4, device=device),
        edge_type=torch.randint(0, 3, (3,), device=device),
        timestamps=torch.arange(T, dtype=torch.float32, device=device).unsqueeze(0).expand(B, -1)
    )


@pytest.fixture
def basic_model_config():
    """Provide basic ModelConfig for testing."""
    from models.core.data_structures import ModelConfig
    
    return ModelConfig(
        input_dim=8,
        hidden_dim=32,
        num_heads=4,
        temporal_decay=0.9,
        gate_threshold=0.5
    )


@pytest.fixture
def node_type_registry():
    """Provide NodeTypeRegistry with some registered nodes."""
    from models.core.data_structures import NodeTypeRegistry, NodeType
    
    registry = NodeTypeRegistry(num_nodes=6, embedding_dim=16)
    
    # Register mixed node types
    registry.register_node(0, NodeType.CONTINUOUS)
    registry.register_node(1, NodeType.CONTINUOUS)
    registry.register_node(2, NodeType.DISCRETE)
    registry.register_node(3, NodeType.DISCRETE)
    registry.register_node(4, NodeType.CONTINUOUS)
    registry.register_node(5, NodeType.DISCRETE)
    
    return registry


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "unit: Unit tests for individual components")
    config.addinivalue_line("markers", "property: Property-based tests using Hypothesis")
    config.addinivalue_line("markers", "integration: Integration tests for component interactions")
    config.addinivalue_line("markers", "slow: Tests that take longer to run")
    config.addinivalue_line("markers", "gpu: Tests that require GPU")


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers automatically."""
    for item in items:
        # Add property marker to property-based tests
        if "property_tests" in str(item.fspath):
            item.add_marker(pytest.mark.property)
        
        # Add unit marker to unit tests
        if "unit_tests" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        
        # Add slow marker to tests with many examples
        if hasattr(item, 'pytestmark'):
            for mark in item.pytestmark:
                if mark.name == 'hypothesis' and hasattr(mark, 'kwargs'):
                    if mark.kwargs.get('max_examples', 0) > 100:
                        item.add_marker(pytest.mark.slow)


@pytest.fixture(autouse=True)
def cleanup_cuda_cache():
    """Clean up CUDA cache after each test to prevent memory issues."""
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Custom assertions for tensor comparisons
def assert_tensor_equal(actual, expected, rtol=1e-5, atol=1e-8):
    """Assert that two tensors are equal within tolerance."""
    assert actual.shape == expected.shape, f"Shape mismatch: {actual.shape} vs {expected.shape}"
    assert torch.allclose(actual, expected, rtol=rtol, atol=atol), \
        f"Tensors not equal within tolerance. Max diff: {torch.max(torch.abs(actual - expected))}"


def assert_tensor_finite(tensor):
    """Assert that tensor contains only finite values."""
    assert torch.isfinite(tensor).all(), f"Tensor contains non-finite values: {tensor}"


def assert_tensor_shape(tensor, expected_shape):
    """Assert that tensor has expected shape."""
    assert tensor.shape == expected_shape, f"Shape mismatch: {tensor.shape} vs {expected_shape}"


# Make custom assertions available to all tests
pytest.assert_tensor_equal = assert_tensor_equal
pytest.assert_tensor_finite = assert_tensor_finite
pytest.assert_tensor_shape = assert_tensor_shape