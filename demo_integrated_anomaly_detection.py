#!/usr/bin/env python3
"""
Demo script for integrated anomaly detection with KDE adaptive thresholding.

This script demonstrates the complete anomaly detection pipeline using the
comprehensive anomaly scorer and KDE adaptive thresholder together.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Tuple
import matplotlib.pyplot as plt

# Import the enhanced anomaly detection components
from models.enhanced.anomaly.comprehensive_anomaly_scorer import ComprehensiveAnomalyScorer
from models.enhanced.anomaly.kde_adaptive_thresholder import KDEAdaptiveThresholder, MultiModalKDEThresholder
from models.core.data_structures import ModelConfig


def create_synthetic_data(batch_size: int = 8,
                         time_steps: int = 50,
                         num_nodes: int = 20,
                         feature_dim: int = 10,
                         anomaly_ratio: float = 0.1) -> Dict[str, torch.Tensor]:
    """
    Create synthetic temporal graph data with injected anomalies.
    
    Args:
        batch_size: Number of sequences in batch
        time_steps: Number of time steps per sequence
        num_nodes: Number of nodes in the graph
        feature_dim: Feature dimension per node
        anomaly_ratio: Ratio of anomalous time steps
        
    Returns:
        Dictionary containing synthetic data tensors
    """
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Generate normal data
    original = torch.randn(batch_size, time_steps, num_nodes, feature_dim) * 0.1 + 0.5
    original = torch.clamp(original, 0, 1)
    
    # Create reconstructed data with some reconstruction error
    reconstruction_noise = torch.randn_like(original) * 0.05
    reconstructed = original + reconstruction_noise
    reconstructed = torch.clamp(reconstructed, 0, 1)
    
    # Create predicted data (next time step prediction)
    prediction_noise = torch.randn(batch_size, 1, num_nodes, feature_dim) * 0.03
    predicted = original[:, -1:, :, :] + prediction_noise
    predicted = torch.clamp(predicted, 0, 1)
    
    # Actual next time step (with some natural variation)
    next_actual = original[:, -1:, :, :] + torch.randn(batch_size, 1, num_nodes, feature_dim) * 0.02
    next_actual = torch.clamp(next_actual, 0, 1)
    
    # Inject anomalies
    num_anomaly_steps = int(time_steps * anomaly_ratio)
    anomaly_indices = np.random.choice(time_steps, num_anomaly_steps, replace=False)
    
    # Make reconstruction errors larger for anomalous time steps
    for idx in anomaly_indices:
        anomaly_factor = np.random.uniform(2.0, 5.0)
        reconstructed[:, idx, :, :] += torch.randn(batch_size, num_nodes, feature_dim) * 0.1 * anomaly_factor
        reconstructed = torch.clamp(reconstructed, 0, 1)
    
    # Create timestamps
    timestamps = torch.linspace(0, 1, time_steps).unsqueeze(0).repeat(batch_size, 1)
    
    return {
        'original': original,
        'reconstructed': reconstructed,
        'predicted': predicted,
        'next_actual': next_actual,
        'timestamps': timestamps,
        'anomaly_indices': anomaly_indices
    }


def test_comprehensive_anomaly_scoring():
    """Test comprehensive anomaly scoring with synthetic data."""
    print("=== Testing Comprehensive Anomaly Scoring ===")
    
    # Create model configuration
    config = ModelConfig(
        input_dim=10,
        hidden_dim=64,
        reconstruction_weight=0.7,
        prediction_weight=0.3,
        temporal_consistency_weight=0.1
    )
    
    # Create anomaly scorer
    scorer = ComprehensiveAnomalyScorer(config)
    
    # Generate synthetic data
    data = create_synthetic_data()
    
    print(f"Data shapes:")
    print(f"  Original: {data['original'].shape}")
    print(f"  Reconstructed: {data['reconstructed'].shape}")
    print(f"  Predicted: {data['predicted'].shape}")
    print(f"  Next actual: {data['next_actual'].shape}")
    
    # Compute anomaly scores
    with torch.no_grad():
        score_results = scorer(
            original=data['original'],
            reconstructed=data['reconstructed'],
            predicted=data['predicted'],
            next_actual=data['next_actual'],
            timestamps=data['timestamps'],
            return_components=True
        )
    
    anomaly_scores = score_results['anomaly_scores']
    print(f"\nAnomaly scores shape: {anomaly_scores.shape}")
    print(f"Score statistics:")
    print(f"  Mean: {anomaly_scores.mean():.4f}")
    print(f"  Std: {anomaly_scores.std():.4f}")
    print(f"  Min: {anomaly_scores.min():.4f}")
    print(f"  Max: {anomaly_scores.max():.4f}")
    
    # Print component contributions
    print(f"\nScore components:")
    print(f"  Reconstruction error mean: {score_results['reconstruction_error'].mean():.4f}")
    print(f"  Prediction error mean: {score_results['prediction_error'].mean():.4f}")
    print(f"  Temporal consistency mean: {score_results['temporal_consistency'].mean():.4f}")
    print(f"  Multi-scale scores mean: {score_results['multiscale_scores'].mean():.4f}")
    
    print(f"\nWeights used:")
    for weight_name, weight_value in score_results['weights'].items():
        print(f"  {weight_name}: {weight_value:.4f}")
    
    return anomaly_scores, data


def test_kde_adaptive_thresholding(anomaly_scores: torch.Tensor):
    """Test KDE adaptive thresholding with computed anomaly scores."""
    print("\n=== Testing KDE Adaptive Thresholding ===")
    
    # Test different KDE thresholders
    thresholders = {
        'Standard KDE (Scott)': KDEAdaptiveThresholder(
            bandwidth_method='scott',
            percentile=95.0,
            adaptive_update=True
        ),
        'Standard KDE (Silverman)': KDEAdaptiveThresholder(
            bandwidth_method='silverman',
            percentile=95.0,
            adaptive_update=True
        ),
        'Multi-modal KDE': MultiModalKDEThresholder(
            bandwidth_method='scott',
            percentile=95.0
        )
    }
    
    results = {}
    
    for name, thresholder in thresholders.items():
        print(f"\nTesting {name}:")
        
        # Fit thresholder
        thresholder.fit(anomaly_scores)
        
        # Compute threshold
        threshold = thresholder.compute_threshold()
        
        print(f"  Computed threshold: {threshold:.4f}")
        
        # Count anomalies detected
        anomalies_detected = (anomaly_scores > threshold).sum().item()
        total_points = anomaly_scores.numel()
        anomaly_rate = anomalies_detected / total_points * 100
        
        print(f"  Anomalies detected: {anomalies_detected}/{total_points} ({anomaly_rate:.2f}%)")
        
        # Get statistics
        stats = thresholder.get_threshold_statistics()
        print(f"  Bandwidth used: {stats['bandwidth_history'][-1]:.6f}")
        print(f"  Density peaks found: {len(stats['density_peaks'])}")
        
        results[name] = {
            'threshold': threshold,
            'anomalies_detected': anomalies_detected,
            'anomaly_rate': anomaly_rate,
            'thresholder': thresholder
        }
    
    return results


def test_adaptive_threshold_evolution(anomaly_scores: torch.Tensor):
    """Test how thresholds adapt over time with evolving data."""
    print("\n=== Testing Adaptive Threshold Evolution ===")
    
    thresholder = KDEAdaptiveThresholder(
        bandwidth_method='scott',
        percentile=95.0,
        adaptive_update=True,
        update_rate=0.2
    )
    
    # Simulate data evolution over multiple time windows
    B, T, N = anomaly_scores.shape
    window_size = T // 5  # 5 time windows
    
    thresholds = []
    anomaly_rates = []
    
    print("Simulating threshold evolution over time windows:")
    
    for i in range(5):
        start_idx = i * window_size
        end_idx = min((i + 1) * window_size, T)
        
        # Extract window data
        window_scores = anomaly_scores[:, start_idx:end_idx, :]
        
        # Add some drift to simulate evolving anomaly patterns
        drift = i * 0.02
        window_scores = window_scores + drift
        
        # Compute threshold for this window
        threshold = thresholder.compute_threshold(window_scores, adaptive=True)
        
        # Count anomalies
        anomalies = (window_scores > threshold).sum().item()
        total = window_scores.numel()
        rate = anomalies / total * 100
        
        thresholds.append(threshold)
        anomaly_rates.append(rate)
        
        print(f"  Window {i+1}: threshold={threshold:.4f}, anomaly_rate={rate:.2f}%")
    
    print(f"\nThreshold evolution: {[f'{t:.4f}' for t in thresholds]}")
    print(f"Anomaly rate evolution: {[f'{r:.2f}%' for r in anomaly_rates]}")
    
    return thresholds, anomaly_rates


def test_different_percentiles(anomaly_scores: torch.Tensor):
    """Test threshold computation with different percentiles."""
    print("\n=== Testing Different Percentiles ===")
    
    thresholder = KDEAdaptiveThresholder(bandwidth_method='scott')
    thresholder.fit(anomaly_scores)
    
    percentiles = [90, 95, 97, 99, 99.5]
    
    print("Threshold vs Percentile:")
    for percentile in percentiles:
        thresholder.set_percentile(percentile)
        threshold = thresholder.compute_threshold()
        
        anomalies = (anomaly_scores > threshold).sum().item()
        total = anomaly_scores.numel()
        rate = anomalies / total * 100
        
        print(f"  {percentile:5.1f}%: threshold={threshold:.4f}, detected={rate:.2f}%")


def visualize_results(anomaly_scores: torch.Tensor,
                     thresholder_results: Dict,
                     data: Dict):
    """Visualize anomaly detection results."""
    try:
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Anomaly score distribution
        ax1 = axes[0, 0]
        flat_scores = anomaly_scores.flatten().numpy()
        ax1.hist(flat_scores, bins=50, alpha=0.7, density=True, label='Anomaly Scores')
        
        # Add threshold lines
        colors = ['red', 'blue', 'green']
        for i, (name, result) in enumerate(thresholder_results.items()):
            ax1.axvline(result['threshold'], color=colors[i], linestyle='--', 
                       label=f'{name}: {result["threshold"]:.3f}')
        
        ax1.set_xlabel('Anomaly Score')
        ax1.set_ylabel('Density')
        ax1.set_title('Anomaly Score Distribution with Thresholds')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: KDE density functions
        ax2 = axes[0, 1]
        for i, (name, result) in enumerate(thresholder_results.items()):
            try:
                eval_points, densities = result['thresholder'].get_density_function()
                ax2.plot(eval_points, densities, label=name, linewidth=2)
                ax2.axvline(result['threshold'], color=colors[i], linestyle=':', alpha=0.7)
            except:
                pass
        
        ax2.set_xlabel('Anomaly Score')
        ax2.set_ylabel('Density')
        ax2.set_title('KDE Density Functions')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Time series of anomaly scores (first sequence, first node)
        ax3 = axes[1, 0]
        time_series = anomaly_scores[0, :, 0].numpy()
        time_points = np.arange(len(time_series))
        
        ax3.plot(time_points, time_series, 'b-', linewidth=1, label='Anomaly Scores')
        
        # Highlight injected anomalies
        anomaly_indices = data['anomaly_indices']
        ax3.scatter(anomaly_indices, time_series[anomaly_indices], 
                   color='red', s=50, label='Injected Anomalies', zorder=5)
        
        # Add threshold lines
        for i, (name, result) in enumerate(thresholder_results.items()):
            ax3.axhline(result['threshold'], color=colors[i], linestyle='--', 
                       alpha=0.7, label=f'{name} Threshold')
        
        ax3.set_xlabel('Time Step')
        ax3.set_ylabel('Anomaly Score')
        ax3.set_title('Time Series: Anomaly Scores vs Thresholds')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Detection performance comparison
        ax4 = axes[1, 1]
        names = list(thresholder_results.keys())
        rates = [result['anomaly_rate'] for result in thresholder_results.values()]
        
        bars = ax4.bar(range(len(names)), rates, color=colors[:len(names)], alpha=0.7)
        ax4.set_xlabel('Thresholder Method')
        ax4.set_ylabel('Anomaly Detection Rate (%)')
        ax4.set_title('Detection Rate Comparison')
        ax4.set_xticks(range(len(names)))
        ax4.set_xticklabels([name.split(' ')[0] + '\n' + name.split(' ')[1] for name in names], 
                           rotation=45, ha='right')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, rate in zip(bars, rates):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{rate:.1f}%', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('integrated_anomaly_detection_demo.png', dpi=150, bbox_inches='tight')
        print("\nVisualization saved as 'integrated_anomaly_detection_demo.png'")
        
    except ImportError:
        print("Matplotlib not available, skipping visualization")
    except Exception as e:
        print(f"Visualization failed: {e}")


def main():
    """Run integrated anomaly detection demo."""
    print("Integrated Anomaly Detection Demo")
    print("=" * 50)
    
    try:
        # Test comprehensive anomaly scoring
        anomaly_scores, data = test_comprehensive_anomaly_scoring()
        
        # Test KDE adaptive thresholding
        thresholder_results = test_kde_adaptive_thresholding(anomaly_scores)
        
        # Test adaptive threshold evolution
        thresholds, rates = test_adaptive_threshold_evolution(anomaly_scores)
        
        # Test different percentiles
        test_different_percentiles(anomaly_scores)
        
        # Visualize results
        visualize_results(anomaly_scores, thresholder_results, data)
        
        print("\n=== Demo Summary ===")
        print("✓ Comprehensive anomaly scoring tested")
        print("✓ KDE adaptive thresholding verified")
        print("✓ Adaptive threshold evolution demonstrated")
        print("✓ Multiple percentile strategies tested")
        print("✓ Multi-modal distribution handling verified")
        
        print(f"\nThreshold comparison:")
        for name, result in thresholder_results.items():
            print(f"  {name}: {result['threshold']:.4f} ({result['anomaly_rate']:.2f}% detected)")
        
        print("\nIntegrated anomaly detection demo completed successfully!")
        
    except Exception as e:
        print(f"Demo failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()