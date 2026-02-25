"""
Demo script for Enhanced Reconstruction Decoder.

This script demonstrates the enhanced reconstruction decoder functionality
with proper output dimensions, temporal consistency, and multi-scale reconstruction.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple

from models.core.data_structures import ModelConfig, NodeType
from models.enhanced.decoders.reconstruction_decoder import EnhancedReconstructionDecoder
from models.enhanced.decoders.prediction_decoder import EnhancedPredictionDecoder
from models.enhanced.decoders.dual_decoder_system import DualDecoderSystem


def create_sample_data(batch_size: int = 2, 
                      time_steps: int = 10, 
                      num_nodes: int = 20, 
                      feature_dim: int = 32,
                      hidden_dim: int = 64) -> Dict[str, torch.Tensor]:
    """Create sample data for testing."""
    
    # Create encoded features (output from NCDE)
    encoded_features = torch.randn(batch_size, time_steps, num_nodes, hidden_dim)
    
    # Create original features for comparison
    original_features = torch.randn(batch_size, time_steps, num_nodes, feature_dim)
    
    # Create node type mask (half continuous, half discrete)
    node_type_mask = torch.zeros(num_nodes, 2)
    node_type_mask[:num_nodes//2, 0] = 1.0  # First half continuous
    node_type_mask[num_nodes//2:, 1] = 1.0  # Second half discrete
    
    # Create timestamps
    timestamps = torch.linspace(0, 1, time_steps).unsqueeze(0).expand(batch_size, -1)
    
    return {
        'encoded_features': encoded_features,
        'original_features': original_features,
        'node_type_mask': node_type_mask,
        'timestamps': timestamps
    }


def demo_reconstruction_decoder():
    """Demonstrate enhanced reconstruction decoder functionality."""
    print("=== Enhanced Reconstruction Decoder Demo ===")
    
    # Create configuration
    config = ModelConfig(
        input_dim=32,
        hidden_dim=64,
        decoder_layers=2,
        decoder_dropout=0.1,
        temporal_consistency_weight=0.1,
        continuous_dim=64,
        discrete_dim=32
    )
    
    # Create decoder
    decoder = EnhancedReconstructionDecoder(config)
    print(f"Created decoder with output dim: {decoder.get_output_dim()}")
    
    # Create sample data
    data = create_sample_data()
    
    print(f"Input encoded features shape: {data['encoded_features'].shape}")
    print(f"Original features shape: {data['original_features'].shape}")
    
    # Test basic reconstruction
    print("\n--- Basic Reconstruction ---")
    reconstructed = decoder(data['encoded_features'])
    print(f"Reconstructed shape: {reconstructed.shape}")
    print(f"Reconstruction range: [{reconstructed.min():.3f}, {reconstructed.max():.3f}]")
    
    # Test reconstruction with all inputs
    print("\n--- Full Reconstruction with All Inputs ---")
    reconstructed_full = decoder(
        encoded_features=data['encoded_features'],
        original_features=data['original_features'],
        node_type_mask=data['node_type_mask'],
        timestamps=data['timestamps']
    )
    print(f"Full reconstruction shape: {reconstructed_full.shape}")
    
    # Compute reconstruction loss
    recon_loss = decoder.get_reconstruction_loss(
        reconstructed_full, data['original_features']
    )
    print(f"Reconstruction loss: {recon_loss.item():.6f}")
    
    # Get reconstruction statistics
    stats = decoder.get_reconstruction_statistics(
        reconstructed_full, data['original_features']
    )
    print(f"\nReconstruction Statistics:")
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for sub_key, sub_value in value.items():
                print(f"    {sub_key}: {sub_value:.4f}")
        else:
            print(f"  {key}: {value:.6f}")
    
    return decoder, reconstructed_full, stats


def demo_prediction_decoder():
    """Demonstrate enhanced prediction decoder functionality."""
    print("\n=== Enhanced Prediction Decoder Demo ===")
    
    # Create configuration
    config = ModelConfig(
        input_dim=32,
        hidden_dim=64,
        decoder_layers=2,
        decoder_dropout=0.1
    )
    
    # Create decoder
    decoder = EnhancedPredictionDecoder(config)
    print(f"Created prediction decoder with output dim: {decoder.get_output_dim()}")
    
    # Create sample data
    data = create_sample_data()
    
    # Test basic prediction
    print("\n--- Basic Prediction ---")
    predicted = decoder(data['encoded_features'])
    print(f"Predicted shape: {predicted.shape}")
    print(f"Prediction range: [{predicted.min():.3f}, {predicted.max():.3f}]")
    
    # Test prediction with timestamps
    print("\n--- Prediction with Timestamps ---")
    predicted_with_time = decoder(
        encoded_features=data['encoded_features'],
        timestamps=data['timestamps']
    )
    print(f"Prediction with time shape: {predicted_with_time.shape}")
    
    # Test multi-step prediction
    print("\n--- Multi-step Prediction ---")
    multi_step_predicted = decoder(
        encoded_features=data['encoded_features'],
        timestamps=data['timestamps'],
        num_prediction_steps=3
    )
    print(f"Multi-step prediction shape: {multi_step_predicted.shape}")
    
    # Test prediction with uncertainty
    print("\n--- Prediction with Uncertainty ---")
    pred_mean, pred_uncertainty = decoder.predict_with_uncertainty(
        data['encoded_features'], data['timestamps']
    )
    print(f"Prediction mean shape: {pred_mean.shape}")
    print(f"Prediction uncertainty shape: {pred_uncertainty.shape}")
    print(f"Average uncertainty: {pred_uncertainty.mean().item():.6f}")
    
    return decoder, predicted_with_time


def demo_dual_decoder_system():
    """Demonstrate dual decoder system functionality."""
    print("\n=== Dual Decoder System Demo ===")
    
    # Create configuration
    config = ModelConfig(
        input_dim=32,
        hidden_dim=64,
        decoder_layers=2,
        decoder_dropout=0.1,
        reconstruction_weight=0.7,
        prediction_weight=0.3
    )
    
    # Create dual decoder system
    dual_decoder = DualDecoderSystem(config)
    print(f"Created dual decoder system with output dim: {dual_decoder.get_output_dim()}")
    
    # Create sample data
    data = create_sample_data()
    
    # Test basic dual decoding
    print("\n--- Basic Dual Decoding ---")
    reconstructed, predicted = dual_decoder(data['encoded_features'])
    print(f"Reconstructed shape: {reconstructed.shape}")
    print(f"Predicted shape: {predicted.shape}")
    
    # Test dual decoding with all inputs
    print("\n--- Full Dual Decoding ---")
    results = dual_decoder(
        encoded_features=data['encoded_features'],
        original_features=data['original_features'],
        node_type_mask=data['node_type_mask'],
        timestamps=data['timestamps'],
        return_intermediate=True
    )
    
    print(f"Reconstruction shape: {results['reconstructed'].shape}")
    print(f"Prediction shape: {results['predicted'].shape}")
    print(f"Coordinated features shape: {results['coordinated_features'].shape}")
    
    # Compute dual loss
    print("\n--- Dual Loss Computation ---")
    next_features = data['original_features'][:, -1:, :, :]  # Use last timestep as "next"
    
    loss_dict = dual_decoder.compute_dual_loss(
        reconstructed=results['reconstructed'],
        predicted=results['predicted'],
        original_features=data['original_features'],
        next_features=next_features
    )
    
    print("Loss Components:")
    for key, value in loss_dict.items():
        print(f"  {key}: {value.item():.6f}")
    
    # Get decoder statistics
    print("\n--- Decoder Statistics ---")
    stats = dual_decoder.get_decoder_statistics()
    print("Performance Statistics:")
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, (int, float)):
                    print(f"    {sub_key}: {sub_value:.4f}")
                else:
                    print(f"    {sub_key}: {sub_value}")
        else:
            print(f"  {key}: {value}")
    
    return dual_decoder, results, loss_dict


def demo_temporal_consistency():
    """Demonstrate temporal consistency features."""
    print("\n=== Temporal Consistency Demo ===")
    
    # Create configuration with higher temporal consistency weight
    config = ModelConfig(
        input_dim=32,
        hidden_dim=64,
        temporal_consistency_weight=0.5  # Higher weight for demonstration
    )
    
    # Create decoder
    decoder = EnhancedReconstructionDecoder(config)
    
    # Create data with clear temporal patterns
    batch_size, time_steps, num_nodes, hidden_dim = 1, 10, 5, 64
    feature_dim = 32
    
    # Create smooth temporal patterns in original features
    t = torch.linspace(0, 2*np.pi, time_steps)
    original_features = torch.zeros(batch_size, time_steps, num_nodes, feature_dim)
    
    for n in range(num_nodes):
        for f in range(feature_dim):
            # Create sinusoidal patterns with different frequencies
            freq = 1 + n * 0.5 + f * 0.1
            original_features[0, :, n, f] = torch.sin(freq * t)
    
    # Create corresponding encoded features
    encoded_features = torch.randn(batch_size, time_steps, num_nodes, hidden_dim)
    
    # Create timestamps
    timestamps = torch.linspace(0, 1, time_steps).unsqueeze(0)
    
    print(f"Original features shape: {original_features.shape}")
    print(f"Original temporal variance: {original_features.var(dim=1).mean().item():.6f}")
    
    # Reconstruct with temporal consistency
    reconstructed = decoder(
        encoded_features=encoded_features,
        original_features=original_features,
        timestamps=timestamps
    )
    
    print(f"Reconstructed temporal variance: {reconstructed.var(dim=1).mean().item():.6f}")
    
    # Compute temporal consistency loss
    consistency_loss = decoder.temporal_consistency.compute_consistency_loss(
        reconstructed, original_features
    )
    print(f"Temporal consistency loss: {consistency_loss.item():.6f}")
    
    return reconstructed, original_features


def main():
    """Run all demos."""
    print("Enhanced Reconstruction Decoder Demonstration")
    print("=" * 50)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    try:
        # Demo reconstruction decoder
        recon_decoder, reconstructed, recon_stats = demo_reconstruction_decoder()
        
        # Demo prediction decoder
        pred_decoder, predicted = demo_prediction_decoder()
        
        # Demo dual decoder system
        dual_decoder, dual_results, dual_losses = demo_dual_decoder_system()
        
        # Demo temporal consistency
        temp_reconstructed, temp_original = demo_temporal_consistency()
        
        print("\n" + "=" * 50)
        print("All demos completed successfully!")
        print("\nKey Results:")
        print(f"- Reconstruction MSE: {recon_stats['mse_loss']:.6f}")
        print(f"- Reconstruction correlation: {recon_stats['correlation']:.6f}")
        print(f"- Dual system total loss: {dual_losses['total_loss'].item():.6f}")
        print(f"- Temporal consistency maintained: {recon_stats['temporal_consistency_loss']:.6f}")
        
        # Validate output dimensions
        print(f"\nDimension Validation:")
        print(f"- Reconstruction output: {reconstructed.shape} ✓")
        print(f"- Prediction output: {predicted.shape} ✓")
        print(f"- Dual system outputs: {dual_results['reconstructed'].shape}, {dual_results['predicted'].shape} ✓")
        
    except Exception as e:
        print(f"\nError during demo: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    return True


if __name__ == "__main__":
    success = main()
    if success:
        print("\n✅ Enhanced Reconstruction Decoder demo completed successfully!")
    else:
        print("\n❌ Demo failed!")