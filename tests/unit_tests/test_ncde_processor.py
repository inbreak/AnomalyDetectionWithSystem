"""
Unit tests for NCDE Processor implementation.

Tests the complete NCDE processor including control functions,
time interpolation, and numerical stability mechanisms.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import patch, MagicMock

from models.enhanced.ncde.ncde_processor import NCDEProcessor
from models.enhanced.ncde.control_function import ControlFunctionNetwork, AdaptiveControlFunction
from models.enhanced.ncde.interpolation import TimeInterpolator, TemporalPositionEncoder
from models.enhanced.ncde.stability import NumericalStabilizer, RNNFallback


class TestNCDEProcessor:
    """Test suite for NCDEProcessor."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        B, T, N, D = 2, 5, 3, 4
        
        # Create sample node features
        node_features = torch.randn(B, T, N, D)
        
        # Create sample timestamps
        timestamps = torch.zeros(B, T)
        for b in range(B):
            timestamps[b] = torch.linspace(0, 1, T)
            
        return {
            'node_features': node_features,
            'timestamps': timestamps,
            'B': B, 'T': T, 'N': N, 'D': D
        }
        
    @pytest.fixture
    def ncde_processor(self):
        """Create NCDE processor for testing."""
        return NCDEProcessor(
            input_dim=4,
            hidden_dim=8,
            output_dim=4,
            solver='euler',  # Use simple solver for testing
            interpolation_method='linear',  # Use simple interpolation
            use_adaptive_control=False,  # Use basic control for testing
            enable_checkpointing=False  # Disable checkpointing for testing
        )
        
    def test_ncde_processor_initialization(self):
        """Test NCDE processor initialization."""
        processor = NCDEProcessor(
            input_dim=4,
            hidden_dim=8,
            output_dim=6
        )
        
        assert processor.input_dim == 4
        assert processor.hidden_dim == 8
        assert processor.output_dim == 6
        assert isinstance(processor.control_function, AdaptiveControlFunction)
        assert isinstance(processor.time_interpolator, TimeInterpolator)
        assert isinstance(processor.stabilizer, NumericalStabilizer)
        assert isinstance(processor.rnn_fallback, RNNFallback)
        
    def test_ncde_processor_forward_basic(self, ncde_processor, sample_data):
        """Test basic forward pass."""
        node_features = sample_data['node_features']
        timestamps = sample_data['timestamps']
        B, T, N, D = sample_data['B'], sample_data['T'], sample_data['N'], sample_data['D']
        
        output = ncde_processor(node_features, timestamps)
        
        # Check output shape
        assert output.shape == (B, T, N, ncde_processor.output_dim)
        
        # Check output is finite
        assert torch.isfinite(output).all()
        
    def test_ncde_processor_forward_with_edges(self, ncde_processor, sample_data):
        """Test forward pass with edge information."""
        node_features = sample_data['node_features']
        timestamps = sample_data['timestamps']
        N = sample_data['N']
        
        # Create sample edge data
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
        edge_attr = torch.randn(3, 2)
        
        output = ncde_processor(node_features, timestamps, edge_index, edge_attr)
        
        # Check output shape
        assert output.shape == (sample_data['B'], sample_data['T'], N, ncde_processor.output_dim)
        
    def test_ncde_processor_single_timestep(self, ncde_processor):
        """Test processing with single time step."""
        B, T, N, D = 2, 1, 3, 4
        
        node_features = torch.randn(B, T, N, D)
        timestamps = torch.zeros(B, T)
        
        output = ncde_processor(node_features, timestamps)
        
        assert output.shape == (B, T, N, ncde_processor.output_dim)
        
    def test_ncde_processor_different_batch_sizes(self, ncde_processor):
        """Test processing with different batch sizes."""
        for B in [1, 3, 5]:
            T, N, D = 4, 3, 4
            
            node_features = torch.randn(B, T, N, D)
            timestamps = torch.linspace(0, 1, T).unsqueeze(0).repeat(B, 1)
            
            output = ncde_processor(node_features, timestamps)
            
            assert output.shape == (B, T, N, ncde_processor.output_dim)
            
    def test_ncde_processor_gradient_flow(self, ncde_processor, sample_data):
        """Test gradient flow through NCDE processor."""
        node_features = sample_data['node_features'].requires_grad_(True)
        timestamps = sample_data['timestamps']
        
        output = ncde_processor(node_features, timestamps)
        loss = output.sum()
        loss.backward()
        
        # Check gradients exist
        assert node_features.grad is not None
        assert torch.isfinite(node_features.grad).all()
        
    @patch('models.enhanced.ncde.ncde_processor.warnings.warn')
    def test_ncde_processor_fallback_activation(self, mock_warn, sample_data):
        """Test RNN fallback activation when ODE solving fails."""
        # Create processor that will likely fail
        processor = NCDEProcessor(
            input_dim=4,
            hidden_dim=8,
            output_dim=4,
            solver='dopri5',  # More complex solver that might fail
            rtol=1e-10,  # Very strict tolerance
            atol=1e-10
        )
        
        # Create problematic data (very large values)
        node_features = sample_data['node_features'] * 1e6
        timestamps = sample_data['timestamps']
        
        output = processor(node_features, timestamps)
        
        # Should still produce valid output
        assert output.shape == (sample_data['B'], sample_data['T'], sample_data['N'], 4)
        assert torch.isfinite(output).all()
        
    def test_ncde_processor_stability_stats(self, ncde_processor, sample_data):
        """Test stability statistics tracking."""
        node_features = sample_data['node_features']
        timestamps = sample_data['timestamps']
        
        # Process data
        ncde_processor(node_features, timestamps)
        
        # Get stats
        stats = ncde_processor.get_stability_stats()
        
        assert 'stabilizer_stats' in stats
        assert 'solver_stats' in stats
        assert 'best_solver' in stats
        
        # Reset stats
        ncde_processor.reset_stability_stats()
        new_stats = ncde_processor.get_stability_stats()
        
        # Check stats were reset
        stabilizer_stats = new_stats['stabilizer_stats']
        for key in ['nan_detections', 'gradient_clips', 'fallback_activations']:
            assert stabilizer_stats[key] == 0
            
    def test_ncde_processor_solver_method_change(self, ncde_processor, sample_data):
        """Test changing ODE solver method."""
        node_features = sample_data['node_features']
        timestamps = sample_data['timestamps']
        
        # Test with different solvers
        for solver in ['euler', 'midpoint', 'rk4']:
            ncde_processor.set_solver_method(solver)
            assert ncde_processor.solver == solver
            
            output = ncde_processor(node_features, timestamps)
            assert torch.isfinite(output).all()
            
    def test_ncde_processor_checkpointing_toggle(self, sample_data):
        """Test enabling/disabling gradient checkpointing."""
        processor = NCDEProcessor(
            input_dim=4,
            hidden_dim=8,
            output_dim=4,
            enable_checkpointing=False
        )
        
        assert processor.checkpointing is None
        
        # Enable checkpointing
        processor.enable_gradient_checkpointing(True)
        assert processor.checkpointing is not None
        
        # Disable checkpointing
        processor.enable_gradient_checkpointing(False)
        assert processor.checkpointing is None


class TestControlFunctionNetwork:
    """Test suite for ControlFunctionNetwork."""
    
    @pytest.fixture
    def control_function(self):
        """Create control function for testing."""
        return ControlFunctionNetwork(
            input_dim=8,
            hidden_dim=16,
            output_dim=8,
            num_layers=2
        )
        
    def test_control_function_initialization(self):
        """Test control function initialization."""
        control_func = ControlFunctionNetwork(
            input_dim=4,
            hidden_dim=8,
            output_dim=4
        )
        
        assert control_func.input_dim == 4
        assert control_func.hidden_dim == 8
        assert control_func.output_dim == 4
        
    def test_control_function_forward(self, control_function):
        """Test control function forward pass."""
        B, N, D = 2, 3, 8
        hidden_state = torch.randn(B, N, D)
        
        output = control_function(hidden_state)
        
        assert output.shape == (B, N, D)
        assert torch.isfinite(output).all()
        
    def test_control_function_with_time_derivative(self, control_function):
        """Test control function with time derivative."""
        B, N, D = 2, 3, 8
        hidden_state = torch.randn(B, N, D)
        time_derivative = torch.randn(B, N, D)
        
        output = control_function(hidden_state, time_derivative)
        
        assert output.shape == (B, N, D)
        assert torch.isfinite(output).all()
        
    def test_control_function_jacobian(self, control_function):
        """Test Jacobian computation."""
        B, N, D = 1, 2, 8  # Small size for Jacobian computation
        hidden_state = torch.randn(B, N, D)
        
        jacobian = control_function.compute_jacobian(hidden_state)
        
        assert jacobian.shape == (B, N, D, D)
        assert torch.isfinite(jacobian).all()
        
    def test_control_function_stability_regularization(self, control_function):
        """Test stability regularization."""
        B, N, D = 1, 2, 8
        hidden_state = torch.randn(B, N, D)
        
        reg_loss = control_function.stability_regularization(hidden_state)
        
        assert reg_loss.shape == ()  # Scalar
        assert torch.isfinite(reg_loss).all()
        assert reg_loss >= 0  # Should be non-negative


class TestTimeInterpolator:
    """Test suite for TimeInterpolator."""
    
    @pytest.fixture
    def time_interpolator(self):
        """Create time interpolator for testing."""
        return TimeInterpolator(
            feature_dim=4,
            interpolation_method='linear'
        )
        
    def test_time_interpolator_initialization(self):
        """Test time interpolator initialization."""
        interpolator = TimeInterpolator(
            feature_dim=8,
            interpolation_method='cubic'
        )
        
        assert interpolator.feature_dim == 8
        assert interpolator.interpolation_method == 'cubic'
        
    def test_linear_interpolation(self, time_interpolator):
        """Test linear interpolation."""
        B, T, N, D = 2, 4, 3, 4
        
        features = torch.randn(B, T, N, D)
        timestamps = torch.linspace(0, 1, T).unsqueeze(0).repeat(B, 1)
        query_times = torch.linspace(0, 1, 6).unsqueeze(0).repeat(B, 1)
        
        interpolated = time_interpolator(features, timestamps, query_times)
        
        assert interpolated.shape == (B, 6, N, D)
        assert torch.isfinite(interpolated).all()
        
    def test_cubic_interpolation(self):
        """Test cubic interpolation."""
        interpolator = TimeInterpolator(
            feature_dim=4,
            interpolation_method='cubic'
        )
        
        B, T, N, D = 2, 6, 3, 4  # Need more points for cubic
        
        features = torch.randn(B, T, N, D)
        timestamps = torch.linspace(0, 1, T).unsqueeze(0).repeat(B, 1)
        query_times = torch.linspace(0, 1, 8).unsqueeze(0).repeat(B, 1)
        
        interpolated = interpolator(features, timestamps, query_times)
        
        assert interpolated.shape == (B, 8, N, D)
        assert torch.isfinite(interpolated).all()
        
    def test_neural_interpolation(self):
        """Test neural network-based interpolation."""
        interpolator = TimeInterpolator(
            feature_dim=4,
            interpolation_method='neural',
            learnable_interpolation=True
        )
        
        B, T, N, D = 2, 5, 3, 4
        
        features = torch.randn(B, T, N, D)
        timestamps = torch.linspace(0, 1, T).unsqueeze(0).repeat(B, 1)
        query_times = torch.linspace(0, 1, 7).unsqueeze(0).repeat(B, 1)
        
        interpolated = interpolator(features, timestamps, query_times)
        
        assert interpolated.shape == (B, 7, N, D)
        assert torch.isfinite(interpolated).all()


class TestTemporalPositionEncoder:
    """Test suite for TemporalPositionEncoder."""
    
    @pytest.fixture
    def temporal_encoder(self):
        """Create temporal encoder for testing."""
        return TemporalPositionEncoder(encoding_dim=16)
        
    def test_temporal_encoder_initialization(self):
        """Test temporal encoder initialization."""
        encoder = TemporalPositionEncoder(encoding_dim=32)
        
        assert encoder.encoding_dim == 32
        assert encoder.max_time == 10000.0
        
    def test_temporal_encoding_single_timestamp(self, temporal_encoder):
        """Test encoding single timestamp."""
        timestamp = torch.tensor(5.0)
        
        encoding = temporal_encoder(timestamp)
        
        assert encoding.shape == (16,)
        assert torch.isfinite(encoding).all()
        
    def test_temporal_encoding_batch_timestamps(self, temporal_encoder):
        """Test encoding batch of timestamps."""
        timestamps = torch.tensor([1.0, 2.0, 3.0])
        
        encoding = temporal_encoder(timestamps)
        
        assert encoding.shape == (3, 16)
        assert torch.isfinite(encoding).all()
        
    def test_temporal_encoding_different_times(self, temporal_encoder):
        """Test that different times produce different encodings."""
        time1 = torch.tensor(1.0)
        time2 = torch.tensor(2.0)
        
        encoding1 = temporal_encoder(time1)
        encoding2 = temporal_encoder(time2)
        
        # Encodings should be different
        assert not torch.allclose(encoding1, encoding2)


class TestNumericalStabilizer:
    """Test suite for NumericalStabilizer."""
    
    @pytest.fixture
    def stabilizer(self):
        """Create numerical stabilizer for testing."""
        return NumericalStabilizer(
            gradient_clip_value=1.0,
            nan_detection=True,
            stability_threshold=1e6
        )
        
    def test_stabilizer_initialization(self):
        """Test stabilizer initialization."""
        stabilizer = NumericalStabilizer(
            gradient_clip_value=2.0,
            stability_threshold=1e5
        )
        
        assert stabilizer.gradient_clip_value == 2.0
        assert stabilizer.stability_threshold == 1e5
        
    def test_tensor_stability_check_normal(self, stabilizer):
        """Test stability check with normal tensor."""
        tensor = torch.randn(3, 4)
        
        is_stable = stabilizer.check_tensor_stability(tensor)
        
        assert is_stable is True
        
    def test_tensor_stability_check_nan(self, stabilizer):
        """Test stability check with NaN values."""
        tensor = torch.tensor([[1.0, float('nan')], [2.0, 3.0]])
        
        is_stable = stabilizer.check_tensor_stability(tensor)
        
        assert is_stable is False
        assert stabilizer.stats['nan_detections'] > 0
        
    def test_tensor_stability_check_inf(self, stabilizer):
        """Test stability check with infinite values."""
        tensor = torch.tensor([[1.0, float('inf')], [2.0, 3.0]])
        
        is_stable = stabilizer.check_tensor_stability(tensor)
        
        assert is_stable is False
        assert stabilizer.stats['stability_violations'] > 0
        
    def test_tensor_stabilization(self, stabilizer):
        """Test tensor stabilization."""
        tensor = torch.tensor([[1.0, float('nan')], [float('inf'), 3.0]])
        
        stabilized = stabilizer.stabilize_tensor(tensor, fallback_value=0.0)
        
        assert torch.isfinite(stabilized).all()
        
    def test_gradient_clipping(self, stabilizer):
        """Test gradient clipping."""
        # Create a simple model
        model = nn.Linear(2, 1)
        
        # Create large gradients
        for param in model.parameters():
            param.grad = torch.randn_like(param) * 10
            
        # Clip gradients
        grad_norm = stabilizer.clip_gradients(model.parameters())
        
        assert grad_norm > 0
        
        # Check that gradients were clipped if they exceeded threshold
        total_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                total_norm += param.grad.norm().item() ** 2
        total_norm = total_norm ** 0.5
        
        # If original norm was > clip_value, it should be clipped
        if grad_norm > stabilizer.gradient_clip_value:
            assert total_norm <= stabilizer.gradient_clip_value + 1e-6
        else:
            # If original norm was <= clip_value, it should be unchanged
            assert abs(total_norm - grad_norm) < 1e-6


class TestRNNFallback:
    """Test suite for RNNFallback."""
    
    @pytest.fixture
    def rnn_fallback(self):
        """Create RNN fallback for testing."""
        return RNNFallback(
            input_dim=4,
            hidden_dim=8,
            num_layers=2,
            rnn_type='LSTM'
        )
        
    def test_rnn_fallback_initialization(self):
        """Test RNN fallback initialization."""
        fallback = RNNFallback(
            input_dim=6,
            hidden_dim=12,
            rnn_type='GRU'
        )
        
        assert fallback.input_dim == 6
        assert fallback.hidden_dim == 12
        assert fallback.rnn_type == 'GRU'
        
    def test_rnn_fallback_forward_4d(self, rnn_fallback):
        """Test RNN fallback with 4D input."""
        B, T, N, D = 2, 5, 3, 4
        
        input_sequence = torch.randn(B, T, N, D)
        
        output = rnn_fallback(input_sequence)
        
        assert output.shape == (B, T, N, D)
        assert torch.isfinite(output).all()
        
    def test_rnn_fallback_forward_3d(self, rnn_fallback):
        """Test RNN fallback with 3D input."""
        B_N, T, D = 6, 5, 4
        
        input_sequence = torch.randn(B_N, T, D)
        
        output = rnn_fallback(input_sequence)
        
        assert output.shape == (B_N, T, D)
        assert torch.isfinite(output).all()
        
    def test_rnn_fallback_with_initial_hidden(self, rnn_fallback):
        """Test RNN fallback with initial hidden state."""
        B_N, T, D = 6, 5, 4
        
        input_sequence = torch.randn(B_N, T, D)
        initial_hidden = (
            torch.randn(2, B_N, 8),  # h_0
            torch.randn(2, B_N, 8)   # c_0
        )
        
        output = rnn_fallback(input_sequence, initial_hidden)
        
        assert output.shape == (B_N, T, D)
        assert torch.isfinite(output).all()


if __name__ == '__main__':
    pytest.main([__file__])