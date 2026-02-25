"""
Demo script for Comprehensive Anomaly Scorer.

This script demonstrates the paper-compliant anomaly scoring system according to
formulas 15-16, including weighted reconstruction and prediction error computation,
temporal consistency regularization, and multi-scale anomaly detection.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple

from models.core.data_structures import ModelConfig
from models.enhanced.anomaly.comprehensive_anomaly_scorer import (
    ComprehensiveAnomalyScorer,
    ScaleProcessor,
    TemporalConsistencyAnalyzer,
    AdaptiveWeightController
)


def create_synthetic_data_with_anomalies(batch_size: int = 2, 
                                       time_steps: int = 20, 
                                       num_nodes: int = 8, 
                                       feature_dim: int = 16) -> Dict[str, torch.Tensor]:
    """
    Create synthetic temporal data with injected anomalies.
    
    Args:
        batch_size: Number of batches
        time_steps: Number of time steps
        num_nodes: Number of nodes
        feature_dim: Feature dimension
        
    Returns:
        Dictionary containing synthetic data with anomalies
    """
    print(f"📊 Creating synthetic temporal data with anomalies:")
    print(f"   - Batch size: {batch_size}")
    print(f"   - Time steps: {time_steps}")
    print(f"   - Nodes: {num_nodes}")
    print(f"   - Features: {feature_dim}")
    
    # Generate base data
    torch.manual_seed(42)
    original = torch.randn(batch_size, time_steps, num_nodes, feature_dim)
    
    # Create reconstructed data with small errors
    reconstructed = original + 0.05 * torch.randn_like(original)
    
    # Create predicted data
    predicted = torch.randn(batch_size, 1, num_nodes, feature_dim)
    next_actual = predicted + 0.03 * torch.randn_like(predicted)
    
    # Inject specific anomalies
    print("\n🚨 Injecting anomalies:")
    
    # Reconstruction anomaly in batch 0, time steps 8-10, node 3
    anomaly_magnitude = 2.0
    reconstructed[0, 8:11, 3, :] += anomaly_magnitude
    print(f"   - Reconstruction anomaly: batch 0, time 8-10, node 3 (magnitude: {anomaly_magnitude})")
    
    # Prediction anomaly in batch 1, node 5
    pred_anomaly_magnitude = 3.0
    next_actual[1, 0, 5, :] += pred_anomaly_magnitude
    print(f"   - Prediction anomaly: batch 1, node 5 (magnitude: {pred_anomaly_magnitude})")
    
    # Temporal inconsistency in batch 0, time steps 15-17, node 1
    temp_anomaly_magnitude = 1.5
    reconstructed[0, 15:18, 1, :] = torch.randn_like(reconstructed[0, 15:18, 1, :]) * temp_anomaly_magnitude
    print(f"   - Temporal inconsistency: batch 0, time 15-17, node 1 (magnitude: {temp_anomaly_magnitude})")
    
    # Create timestamps
    timestamps = torch.linspace(0, 1, time_steps).unsqueeze(0).expand(batch_size, time_steps)
    
    return {
        'original': original,
        'reconstructed': reconstructed,
        'predicted': predicted,
        'next_actual': next_actual,
        'timestamps': timestamps,
        'anomaly_locations': {
            'reconstruction': (0, slice(8, 11), 3),
            'prediction': (1, 0, 5),
            'temporal': (0, slice(15, 18), 1)
        }
    }


def demonstrate_basic_scoring():
    """Demonstrate basic anomaly scoring functionality."""
    print("\n" + "="*60)
    print("🎯 BASIC ANOMALY SCORING DEMONSTRATION")
    print("="*60)
    
    # Create configuration
    config = ModelConfig(
        input_dim=16,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        reconstruction_weight=0.7,
        prediction_weight=0.3,
        temporal_consistency_weight=0.1
    )
    
    # Create scorer
    scorer = ComprehensiveAnomalyScorer(config)
    print(f"✅ Created ComprehensiveAnomalyScorer with config:")
    print(f"   - Reconstruction weight: {config.reconstruction_weight}")
    print(f"   - Prediction weight: {config.prediction_weight}")
    print(f"   - Temporal consistency weight: {config.temporal_consistency_weight}")
    
    # Generate test data
    data = create_synthetic_data_with_anomalies()
    
    # Compute anomaly scores
    print(f"\n🔍 Computing comprehensive anomaly scores...")
    with torch.no_grad():
        result = scorer(
            data['original'],
            data['reconstructed'],
            data['predicted'],
            data['next_actual'],
            timestamps=data['timestamps'],
            return_components=True
        )
    
    anomaly_scores = result['anomaly_scores']
    print(f"✅ Computed anomaly scores with shape: {anomaly_scores.shape}")
    
    # Analyze results
    print(f"\n📈 Anomaly Score Analysis:")
    print(f"   - Overall mean: {anomaly_scores.mean().item():.4f}")
    print(f"   - Overall std: {anomaly_scores.std().item():.4f}")
    print(f"   - Min score: {anomaly_scores.min().item():.4f}")
    print(f"   - Max score: {anomaly_scores.max().item():.4f}")
    
    # Check anomaly detection
    anomaly_locs = data['anomaly_locations']
    
    # Reconstruction anomaly
    recon_anomaly_scores = anomaly_scores[anomaly_locs['reconstruction']]
    normal_recon_scores = anomaly_scores[0, :8, 3]
    print(f"\n🚨 Reconstruction Anomaly Detection:")
    print(f"   - Anomaly region mean: {recon_anomaly_scores.mean().item():.4f}")
    print(f"   - Normal region mean: {normal_recon_scores.mean().item():.4f}")
    print(f"   - Detection ratio: {recon_anomaly_scores.mean().item() / normal_recon_scores.mean().item():.2f}x")
    
    # Prediction anomaly (affects entire sequence for that node)
    pred_anomaly_scores = anomaly_scores[1, :, 5]
    normal_pred_scores = anomaly_scores[0, :, 5]
    print(f"\n🎯 Prediction Anomaly Detection:")
    print(f"   - Anomaly batch mean: {pred_anomaly_scores.mean().item():.4f}")
    print(f"   - Normal batch mean: {normal_pred_scores.mean().item():.4f}")
    print(f"   - Detection ratio: {pred_anomaly_scores.mean().item() / normal_pred_scores.mean().item():.2f}x")
    
    # Component analysis
    print(f"\n🔧 Component Analysis:")
    print(f"   - Reconstruction error mean: {result['reconstruction_error'].mean().item():.4f}")
    print(f"   - Prediction error mean: {result['prediction_error'].mean().item():.4f}")
    print(f"   - Temporal consistency mean: {result['temporal_consistency'].mean().item():.4f}")
    print(f"   - Multi-scale scores mean: {result['multiscale_scores'].mean().item():.4f}")
    
    return result, data


def demonstrate_adaptive_weighting():
    """Demonstrate adaptive weighting functionality."""
    print("\n" + "="*60)
    print("⚖️ ADAPTIVE WEIGHTING DEMONSTRATION")
    print("="*60)
    
    # Create controller
    controller = AdaptiveWeightController(
        initial_recon_weight=0.7,
        initial_pred_weight=0.3,
        adaptation_rate=0.1
    )
    
    print(f"✅ Created AdaptiveWeightController:")
    print(f"   - Initial reconstruction weight: 0.7")
    print(f"   - Initial prediction weight: 0.3")
    print(f"   - Adaptation rate: 0.1")
    
    # Simulate different error scenarios
    scenarios = [
        ("High reconstruction error", [2.0, 0.1]),
        ("High prediction error", [0.1, 2.0]),
        ("Balanced errors", [1.0, 1.0]),
        ("Very high reconstruction error", [5.0, 0.1])
    ]
    
    print(f"\n📊 Weight Adaptation Scenarios:")
    
    for scenario_name, (recon_error, pred_error) in scenarios:
        # Reset controller
        controller.reset()
        
        print(f"\n🔍 Scenario: {scenario_name}")
        print(f"   - Reconstruction error: {recon_error}")
        print(f"   - Prediction error: {pred_error}")
        
        # Initial weights
        initial_weights = controller.get_current_weights()
        print(f"   - Initial weights: R={initial_weights['reconstruction']:.3f}, P={initial_weights['prediction']:.3f}")
        
        # Adapt over multiple steps
        for step in range(20):
            weights = controller.get_weights(recon_error, pred_error)
        
        # Final weights
        final_weights = controller.get_current_weights()
        print(f"   - Final weights: R={final_weights['reconstruction']:.3f}, P={final_weights['prediction']:.3f}")
        print(f"   - Weight change: R={final_weights['reconstruction'] - initial_weights['reconstruction']:+.3f}, P={final_weights['prediction'] - initial_weights['prediction']:+.3f}")


def demonstrate_multiscale_detection():
    """Demonstrate multi-scale anomaly detection."""
    print("\n" + "="*60)
    print("🔍 MULTI-SCALE ANOMALY DETECTION DEMONSTRATION")
    print("="*60)
    
    # Create scale processors
    scale_factors = [1, 2, 4]
    processors = [ScaleProcessor(scale_factor=sf, hidden_dim=64) for sf in scale_factors]
    
    print(f"✅ Created {len(processors)} scale processors:")
    for i, sf in enumerate(scale_factors):
        print(f"   - Scale {i+1}: factor={sf}")
    
    # Create test signal with different frequency anomalies
    B, T, N = 1, 50, 3
    
    # Normal signal
    t = torch.linspace(0, 4*np.pi, T)
    normal_signal = torch.sin(t).unsqueeze(0).unsqueeze(-1).expand(B, T, N)
    
    # Add anomalies at different scales
    anomalous_signal = normal_signal.clone()
    
    # High-frequency anomaly (scale 1 should detect)
    anomalous_signal[0, 10:15, 0] += 0.5 * torch.sin(10 * t[10:15])
    
    # Medium-frequency anomaly (scale 2 should detect)
    anomalous_signal[0, 25:35, 1] += 0.3 * torch.sin(3 * t[25:35])
    
    # Low-frequency anomaly (scale 4 should detect)
    anomalous_signal[0, 35:45, 2] += 0.2 * torch.sin(0.5 * t[35:45])
    
    print(f"\n🌊 Created test signals with multi-scale anomalies:")
    print(f"   - Signal shape: {anomalous_signal.shape}")
    print(f"   - High-freq anomaly: time 10-15, node 0")
    print(f"   - Medium-freq anomaly: time 25-35, node 1")
    print(f"   - Low-freq anomaly: time 35-45, node 2")
    
    # Process at different scales
    print(f"\n🔍 Multi-scale processing results:")
    
    with torch.no_grad():
        for i, processor in enumerate(processors):
            scale_output = processor(anomalous_signal)
            
            # Compute anomaly strength for each node
            node_anomalies = []
            for node in range(N):
                node_signal = scale_output[0, :, node]
                anomaly_strength = torch.std(node_signal).item()
                node_anomalies.append(anomaly_strength)
            
            print(f"   - Scale {scale_factors[i]}: Node anomaly strengths = {[f'{x:.3f}' for x in node_anomalies]}")
            
            # Find which node has highest anomaly at this scale
            max_node = np.argmax(node_anomalies)
            print(f"     → Strongest anomaly detected at node {max_node}")


def demonstrate_temporal_consistency():
    """Demonstrate temporal consistency analysis."""
    print("\n" + "="*60)
    print("⏰ TEMPORAL CONSISTENCY ANALYSIS DEMONSTRATION")
    print("="*60)
    
    # Create temporal consistency analyzer
    analyzer = TemporalConsistencyAnalyzer(window_size=5, hidden_dim=64)
    
    print(f"✅ Created TemporalConsistencyAnalyzer:")
    print(f"   - Window size: 5")
    print(f"   - Hidden dimension: 64")
    
    # Create test scenarios
    B, T, N, F = 2, 20, 4, 16
    
    # Scenario 1: Consistent reconstruction
    original1 = torch.randn(B, T, N, F)
    reconstructed1 = original1 + 0.05 * torch.randn_like(original1)  # Small consistent error
    predicted1 = torch.randn(B, 1, N, F)
    
    # Scenario 2: Inconsistent reconstruction
    original2 = torch.randn(B, T, N, F)
    reconstructed2 = original2 + 0.05 * torch.randn_like(original2)
    # Add temporal inconsistency
    reconstructed2[0, 10:15, 1, :] += 2.0 * torch.randn_like(reconstructed2[0, 10:15, 1, :])
    predicted2 = torch.randn(B, 1, N, F)
    
    print(f"\n🔍 Analyzing temporal consistency:")
    
    with torch.no_grad():
        # Analyze consistent scenario
        consistency1 = analyzer(original1, reconstructed1, predicted1)
        print(f"   - Consistent scenario mean inconsistency: {consistency1.mean().item():.4f}")
        print(f"   - Consistent scenario std: {consistency1.std().item():.4f}")
        
        # Analyze inconsistent scenario
        consistency2 = analyzer(original2, reconstructed2, predicted2)
        print(f"   - Inconsistent scenario mean inconsistency: {consistency2.mean().item():.4f}")
        print(f"   - Inconsistent scenario std: {consistency2.std().item():.4f}")
        
        # Check specific anomaly region
        anomaly_region = consistency2[0, 10:15, 1]
        normal_region = consistency2[0, :10, 1]
        print(f"\n🚨 Temporal anomaly detection:")
        print(f"   - Anomaly region (time 10-15, node 1): {anomaly_region.mean().item():.4f}")
        print(f"   - Normal region (time 0-10, node 1): {normal_region.mean().item():.4f}")
        print(f"   - Detection ratio: {anomaly_region.mean().item() / normal_region.mean().item():.2f}x")


def visualize_anomaly_scores(result: Dict, data: Dict):
    """Visualize anomaly scores and components."""
    print("\n" + "="*60)
    print("📊 ANOMALY SCORE VISUALIZATION")
    print("="*60)
    
    try:
        import matplotlib.pyplot as plt
        
        anomaly_scores = result['anomaly_scores'].detach().numpy()
        reconstruction_error = result['reconstruction_error'].detach().numpy()
        prediction_error = result['prediction_error'].detach().numpy()
        temporal_consistency = result['temporal_consistency'].detach().numpy()
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Comprehensive Anomaly Scoring Analysis', fontsize=16)
        
        # Plot 1: Overall anomaly scores for batch 0
        axes[0, 0].imshow(anomaly_scores[0].T, aspect='auto', cmap='viridis')
        axes[0, 0].set_title('Overall Anomaly Scores (Batch 0)')
        axes[0, 0].set_xlabel('Time Steps')
        axes[0, 0].set_ylabel('Nodes')
        axes[0, 0].colorbar = plt.colorbar(axes[0, 0].images[0], ax=axes[0, 0])
        
        # Plot 2: Reconstruction error
        axes[0, 1].imshow(reconstruction_error[0].T, aspect='auto', cmap='Reds')
        axes[0, 1].set_title('Reconstruction Error (Batch 0)')
        axes[0, 1].set_xlabel('Time Steps')
        axes[0, 1].set_ylabel('Nodes')
        
        # Plot 3: Temporal consistency
        axes[1, 0].imshow(temporal_consistency[0].T, aspect='auto', cmap='Blues')
        axes[1, 0].set_title('Temporal Inconsistency (Batch 0)')
        axes[1, 0].set_xlabel('Time Steps')
        axes[1, 0].set_ylabel('Nodes')
        
        # Plot 4: Node-wise anomaly scores over time
        for node in range(min(4, anomaly_scores.shape[2])):
            axes[1, 1].plot(anomaly_scores[0, :, node], label=f'Node {node}')
        axes[1, 1].set_title('Node-wise Anomaly Scores Over Time')
        axes[1, 1].set_xlabel('Time Steps')
        axes[1, 1].set_ylabel('Anomaly Score')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('anomaly_scoring_analysis.png', dpi=300, bbox_inches='tight')
        print(f"✅ Saved visualization to 'anomaly_scoring_analysis.png'")
        
    except ImportError:
        print("⚠️ Matplotlib not available, skipping visualization")
    except Exception as e:
        print(f"⚠️ Visualization failed: {e}")


def main():
    """Main demonstration function."""
    print("🚀 COMPREHENSIVE ANOMALY SCORER DEMONSTRATION")
    print("=" * 80)
    print("This demo showcases the paper-compliant anomaly scoring system")
    print("implementing formulas 15-16 with comprehensive features.")
    print("=" * 80)
    
    try:
        # Basic scoring demonstration
        result, data = demonstrate_basic_scoring()
        
        # Adaptive weighting demonstration
        demonstrate_adaptive_weighting()
        
        # Multi-scale detection demonstration
        demonstrate_multiscale_detection()
        
        # Temporal consistency demonstration
        demonstrate_temporal_consistency()
        
        # Visualization
        visualize_anomaly_scores(result, data)
        
        print("\n" + "="*80)
        print("✅ DEMONSTRATION COMPLETED SUCCESSFULLY!")
        print("="*80)
        print("Key Features Demonstrated:")
        print("  ✓ Comprehensive anomaly scoring (Formulas 15-16)")
        print("  ✓ Weighted reconstruction and prediction errors")
        print("  ✓ Temporal consistency regularization")
        print("  ✓ Multi-scale anomaly detection")
        print("  ✓ Adaptive weight adjustment")
        print("  ✓ Component-wise analysis")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ Demonstration failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()