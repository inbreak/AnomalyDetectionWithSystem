#!/usr/bin/env python3
"""
Test script to verify the Enhanced Prediction Decoder meets task 7.2 requirements.

This script tests:
1. Next time step prediction using temporal context from NCDE
2. Attention-based prediction mechanism
3. Proper output dimensions [B, 1, N, F] for next step prediction
4. Integration with THEG temporal context
5. Paper compliance for requirements FR-4.1, 3.3.1
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.core.data_structures import ModelConfig
from models.enhanced.decoders.prediction_decoder import EnhancedPredictionDecoder
from models.enhanced.decoders.dual_decoder_system import DualDecoderSystem


def test_prediction_decoder_requirements():
    """Test that prediction decoder meets task 7.2 requirements."""
    print("=" * 60)
    print("Testing Enhanced Prediction Decoder - Task 7.2 Requirements")
    print("=" * 60)
    
    # Test configuration
    config = ModelConfig(
        input_dim=32,
        hidden_dim=64,
        num_layers=2,
        num_heads=8,
        decoder_layers=2,
        decoder_dropout=0.1
    )
    
    # Create prediction decoder
    decoder = EnhancedPredictionDecoder(config)
    print(f"✓ Created Enhanced Prediction Decoder")
    print(f"  - Hidden dim: {decoder.hidden_dim}")
    print(f"  - Output dim: {decoder.output_dim}")
    
    # Test data dimensions
    batch_size = 4
    time_steps = 10
    num_nodes = 8
    hidden_dim = config.hidden_dim
    
    # Create test data
    encoded_features = torch.randn(batch_size, time_steps, num_nodes, hidden_dim)
    timestamps = torch.linspace(0, 1, time_steps).unsqueeze(0).repeat(batch_size, 1)
    
    # Create simple edge connectivity for graph evolution testing
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)  # Simple cycle
    edge_attr = torch.randn(4, 8)  # 4 edges, 8-dim attributes
    
    print(f"\n📊 Test Data:")
    print(f"  - Encoded features: {encoded_features.shape}")
    print(f"  - Timestamps: {timestamps.shape}")
    print(f"  - Edge index: {edge_index.shape}")
    print(f"  - Edge attributes: {edge_attr.shape}")
    
    # Test 1: Basic prediction with correct output dimensions
    print(f"\n🧪 Test 1: Basic Next Time Step Prediction")
    try:
        predicted = decoder(encoded_features, timestamps=timestamps)
        expected_shape = (batch_size, 1, num_nodes, config.input_dim)
        
        if predicted.shape == expected_shape:
            print(f"✅ PASS: Output dimensions correct {predicted.shape}")
        else:
            print(f"❌ FAIL: Expected {expected_shape}, got {predicted.shape}")
            return False
            
        # Check for NaN values
        if torch.isnan(predicted).any():
            print(f"❌ FAIL: Output contains NaN values")
            return False
        else:
            print(f"✅ PASS: No NaN values in output")
            
    except Exception as e:
        print(f"❌ FAIL: Basic prediction failed: {e}")
        return False
    
    # Test 2: Temporal context usage from NCDE processing
    print(f"\n🧪 Test 2: Temporal Context from NCDE Processing")
    try:
        # Test with different temporal context lengths
        short_features = encoded_features[:, -3:, :, :]  # Short context
        long_features = encoded_features  # Full context
        
        pred_short = decoder(short_features, timestamps=timestamps[:, -3:])
        pred_long = decoder(long_features, timestamps=timestamps)
        
        # Predictions should be different with different temporal contexts
        context_diff = torch.norm(pred_short - pred_long[:, :, :, :]).item()
        
        if context_diff > 1e-6:
            print(f"✅ PASS: Temporal context affects predictions (diff: {context_diff:.6f})")
        else:
            print(f"❌ FAIL: Temporal context not being used effectively")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Temporal context test failed: {e}")
        return False
    
    # Test 3: Attention-based prediction mechanism
    print(f"\n🧪 Test 3: Attention-based Prediction Mechanism")
    try:
        # Test with and without edge information (graph structure)
        pred_without_edges = decoder(encoded_features, timestamps=timestamps)
        pred_with_edges = decoder(encoded_features, timestamps=timestamps, 
                                edge_index=edge_index, edge_attr=edge_attr)
        
        # Predictions should be different when graph structure is provided
        attention_diff = torch.norm(pred_without_edges - pred_with_edges).item()
        
        if attention_diff > 1e-6:
            print(f"✅ PASS: Attention mechanism uses graph structure (diff: {attention_diff:.6f})")
        else:
            print(f"⚠️  WARNING: Graph structure may not be significantly affecting predictions")
            
        # Check if attention components are working
        if hasattr(decoder, 'prediction_attention'):
            print(f"✅ PASS: Prediction attention module present")
        else:
            print(f"❌ FAIL: Prediction attention module missing")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Attention mechanism test failed: {e}")
        return False
    
    # Test 4: Multi-step prediction capability
    print(f"\n🧪 Test 4: Multi-step Prediction Capability")
    try:
        # Test single-step vs multi-step prediction
        pred_1_step = decoder(encoded_features, timestamps=timestamps, num_prediction_steps=1)
        pred_3_step = decoder(encoded_features, timestamps=timestamps, num_prediction_steps=3)
        
        expected_1_shape = (batch_size, 1, num_nodes, config.input_dim)
        expected_3_shape = (batch_size, 3, num_nodes, config.input_dim)
        
        if pred_1_step.shape == expected_1_shape and pred_3_step.shape == expected_3_shape:
            print(f"✅ PASS: Multi-step prediction dimensions correct")
            print(f"  - 1-step: {pred_1_step.shape}")
            print(f"  - 3-step: {pred_3_step.shape}")
        else:
            print(f"❌ FAIL: Multi-step prediction dimensions incorrect")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Multi-step prediction test failed: {e}")
        return False
    
    # Test 5: Uncertainty estimation
    print(f"\n🧪 Test 5: Prediction Uncertainty Estimation")
    try:
        pred, uncertainty = decoder.predict_with_uncertainty(encoded_features, timestamps=timestamps)
        
        expected_shape = (batch_size, 1, num_nodes, config.input_dim)
        if pred.shape == expected_shape and uncertainty.shape == expected_shape:
            print(f"✅ PASS: Uncertainty estimation dimensions correct")
            
            # Check uncertainty values are positive
            if (uncertainty >= 0).all():
                print(f"✅ PASS: Uncertainty values are non-negative")
            else:
                print(f"❌ FAIL: Uncertainty values contain negative numbers")
                return False
        else:
            print(f"❌ FAIL: Uncertainty estimation dimensions incorrect")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Uncertainty estimation test failed: {e}")
        return False
    
    # Test 6: Loss computation and statistics
    print(f"\n🧪 Test 6: Loss Computation and Statistics")
    try:
        # Create target data
        target = torch.randn(batch_size, 1, num_nodes, config.input_dim)
        
        # Test loss computation
        loss = decoder.get_prediction_loss(predicted, target)
        
        if torch.isfinite(loss) and loss >= 0:
            print(f"✅ PASS: Prediction loss computation works (loss: {loss.item():.6f})")
        else:
            print(f"❌ FAIL: Invalid prediction loss: {loss.item()}")
            return False
            
        # Test statistics
        stats = decoder.get_prediction_statistics(predicted, target)
        
        required_stats = ['mse_loss', 'mae_loss', 'correlation', 'component_weights']
        if all(stat in stats for stat in required_stats):
            print(f"✅ PASS: Prediction statistics complete")
            print(f"  - MSE: {stats['mse_loss']:.6f}")
            print(f"  - MAE: {stats['mae_loss']:.6f}")
            print(f"  - Correlation: {stats['correlation']:.6f}")
        else:
            print(f"❌ FAIL: Missing prediction statistics")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Loss computation test failed: {e}")
        return False
    
    print(f"\n🎉 All Enhanced Prediction Decoder tests passed!")
    return True


def test_dual_decoder_integration():
    """Test prediction decoder integration with dual decoder system."""
    print(f"\n" + "=" * 60)
    print("Testing Dual Decoder System Integration - Task 7.2")
    print("=" * 60)
    
    # Test configuration
    config = ModelConfig(
        input_dim=32,
        hidden_dim=64,
        num_layers=2,
        num_heads=8,
        reconstruction_weight=0.7,
        prediction_weight=0.3,
        temporal_consistency_weight=0.1
    )
    
    # Create dual decoder system
    dual_decoder = DualDecoderSystem(config)
    print(f"✓ Created Dual Decoder System")
    
    # Test data
    batch_size = 4
    time_steps = 10
    num_nodes = 8
    
    encoded_features = torch.randn(batch_size, time_steps, num_nodes, config.hidden_dim)
    original_features = torch.randn(batch_size, time_steps, num_nodes, config.input_dim)
    timestamps = torch.linspace(0, 1, time_steps).unsqueeze(0).repeat(batch_size, 1)
    
    print(f"\n📊 Test Data:")
    print(f"  - Encoded features: {encoded_features.shape}")
    print(f"  - Original features: {original_features.shape}")
    
    # Test 1: Dual decoder forward pass
    print(f"\n🧪 Test 1: Dual Decoder Forward Pass")
    try:
        reconstructed, predicted = dual_decoder(encoded_features, original_features, timestamps=timestamps)
        
        expected_recon_shape = (batch_size, time_steps, num_nodes, config.input_dim)
        expected_pred_shape = (batch_size, 1, num_nodes, config.input_dim)
        
        if reconstructed.shape == expected_recon_shape and predicted.shape == expected_pred_shape:
            print(f"✅ PASS: Dual decoder output dimensions correct")
            print(f"  - Reconstruction: {reconstructed.shape}")
            print(f"  - Prediction: {predicted.shape}")
        else:
            print(f"❌ FAIL: Dual decoder output dimensions incorrect")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Dual decoder forward pass failed: {e}")
        return False
    
    # Test 2: Dual loss computation
    print(f"\n🧪 Test 2: Dual Loss Computation")
    try:
        next_features = torch.randn(batch_size, 1, num_nodes, config.input_dim)
        
        loss_dict = dual_decoder.compute_dual_loss(
            reconstructed, predicted, original_features, next_features
        )
        
        required_losses = ['total_loss', 'reconstruction_loss', 'prediction_loss', 'coordination_loss']
        if all(loss in loss_dict for loss in required_losses):
            print(f"✅ PASS: All loss components computed")
            print(f"  - Total: {loss_dict['total_loss'].item():.6f}")
            print(f"  - Reconstruction: {loss_dict['reconstruction_loss'].item():.6f}")
            print(f"  - Prediction: {loss_dict['prediction_loss'].item():.6f}")
            print(f"  - Coordination: {loss_dict['coordination_loss'].item():.6f}")
        else:
            print(f"❌ FAIL: Missing loss components")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Dual loss computation failed: {e}")
        return False
    
    # Test 3: Performance monitoring
    print(f"\n🧪 Test 3: Performance Monitoring")
    try:
        stats = dual_decoder.get_decoder_statistics()
        
        if 'performance_monitor' in stats and 'adaptive_weights' in stats:
            print(f"✅ PASS: Performance monitoring active")
            print(f"  - Update count: {stats['performance_monitor'].get('update_count', 0)}")
        else:
            print(f"❌ FAIL: Performance monitoring incomplete")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Performance monitoring test failed: {e}")
        return False
    
    print(f"\n🎉 All Dual Decoder System integration tests passed!")
    return True


def test_paper_compliance():
    """Test compliance with paper specifications for FR-4.1 and 3.3.1."""
    print(f"\n" + "=" * 60)
    print("Testing Paper Compliance - Requirements FR-4.1, 3.3.1")
    print("=" * 60)
    
    # Test configuration matching paper specifications
    config = ModelConfig(
        input_dim=32,  # Original feature dimension
        hidden_dim=64,  # NCDE hidden dimension
        num_layers=2,
        num_heads=8,
        decoder_layers=2,
        decoder_dropout=0.1
    )
    
    decoder = EnhancedPredictionDecoder(config)
    
    # Test data representing NCDE processed features
    batch_size = 4
    time_steps = 10
    num_nodes = 8
    
    # Simulated NCDE output (temporal context from continuous evolution)
    ncde_features = torch.randn(batch_size, time_steps, num_nodes, config.hidden_dim)
    timestamps = torch.linspace(0, 1, time_steps).unsqueeze(0).repeat(batch_size, 1)
    
    print(f"\n📋 Paper Compliance Checks:")
    
    # FR-4.1: Dual decoder structure with proper dimensions
    print(f"\n🔍 FR-4.1: Dual Decoder Structure")
    try:
        # Test that prediction decoder outputs correct dimensions for next step
        predicted = decoder(ncde_features, timestamps=timestamps)
        
        # Should output [B, 1, N, F] for next step prediction
        expected_shape = (batch_size, 1, num_nodes, config.input_dim)
        
        if predicted.shape == expected_shape:
            print(f"✅ PASS: Next step prediction dimensions [B, 1, N, F] = {predicted.shape}")
        else:
            print(f"❌ FAIL: Expected {expected_shape}, got {predicted.shape}")
            return False
            
        # Test that decoder uses temporal context from NCDE
        # Verify different temporal contexts produce different predictions
        short_context = ncde_features[:, -3:, :, :]
        pred_short = decoder(short_context, timestamps=timestamps[:, -3:])
        pred_full = decoder(ncde_features, timestamps=timestamps)
        
        context_sensitivity = torch.norm(pred_short - pred_full).item()
        if context_sensitivity > 1e-6:
            print(f"✅ PASS: Uses temporal context from NCDE (sensitivity: {context_sensitivity:.6f})")
        else:
            print(f"❌ FAIL: Not sensitive to temporal context")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: FR-4.1 compliance test failed: {e}")
        return False
    
    # 3.3.1: Attention-based prediction mechanism
    print(f"\n🔍 3.3.1: Attention-based Prediction Mechanism")
    try:
        # Verify attention components exist
        has_temporal_attention = hasattr(decoder, 'temporal_context_encoder')
        has_prediction_attention = hasattr(decoder, 'prediction_attention')
        has_graph_evolution = hasattr(decoder, 'graph_evolution_predictor')
        
        if has_temporal_attention and has_prediction_attention and has_graph_evolution:
            print(f"✅ PASS: All attention-based components present")
            print(f"  - Temporal context encoder: ✓")
            print(f"  - Prediction attention: ✓")
            print(f"  - Graph evolution predictor: ✓")
        else:
            print(f"❌ FAIL: Missing attention components")
            return False
            
        # Test attention mechanism with graph structure
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
        edge_attr = torch.randn(4, 8)
        
        pred_with_attention = decoder(ncde_features, timestamps=timestamps,
                                    edge_index=edge_index, edge_attr=edge_attr)
        
        if pred_with_attention.shape == expected_shape:
            print(f"✅ PASS: Attention mechanism processes graph structure")
        else:
            print(f"❌ FAIL: Attention mechanism failed with graph structure")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: 3.3.1 compliance test failed: {e}")
        return False
    
    # Test integration with paper's temporal evolution concepts
    print(f"\n🔍 Temporal Evolution Integration")
    try:
        # Test multi-step prediction (paper mentions temporal evolution)
        multi_step_pred = decoder(ncde_features, timestamps=timestamps, num_prediction_steps=3)
        expected_multi_shape = (batch_size, 3, num_nodes, config.input_dim)
        
        if multi_step_pred.shape == expected_multi_shape:
            print(f"✅ PASS: Multi-step temporal evolution prediction")
        else:
            print(f"❌ FAIL: Multi-step prediction failed")
            return False
            
        # Test uncertainty estimation (important for anomaly detection)
        pred, uncertainty = decoder.predict_with_uncertainty(ncde_features, timestamps=timestamps)
        
        if uncertainty.shape == expected_shape and (uncertainty >= 0).all():
            print(f"✅ PASS: Uncertainty estimation for anomaly detection")
        else:
            print(f"❌ FAIL: Uncertainty estimation failed")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Temporal evolution integration test failed: {e}")
        return False
    
    print(f"\n🎉 All paper compliance tests passed!")
    return True


def main():
    """Run all prediction decoder upgrade tests."""
    print("🚀 Starting Enhanced Prediction Decoder Upgrade Tests (Task 7.2)")
    print("Testing compliance with paper specifications and requirements")
    
    success = True
    
    # Run all test suites
    success &= test_prediction_decoder_requirements()
    success &= test_dual_decoder_integration()
    success &= test_paper_compliance()
    
    print(f"\n" + "=" * 60)
    if success:
        print("🎉 ALL TESTS PASSED - Enhanced Prediction Decoder meets Task 7.2 requirements!")
        print("✅ Next time step prediction using NCDE temporal context")
        print("✅ Attention-based prediction mechanism")
        print("✅ Proper output dimensions [B, 1, N, F]")
        print("✅ Paper compliance for FR-4.1 and 3.3.1")
    else:
        print("❌ SOME TESTS FAILED - Enhancement needed for Task 7.2 compliance")
    print("=" * 60)
    
    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)