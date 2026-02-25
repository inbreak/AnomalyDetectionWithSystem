"""
模型测试脚本 - 验证所有组件正确工作
"""

import torch
import numpy as np
from models.thegral_ad import THeGraLAD


def test_model():
    """测试模型完整流程"""

    # 配置
    config = {
        'num_features': 60,
        'hidden_dim': 128,
        'time_encoding_dim': 32,
        'look_window': 20
    }

    # 创建模型
    model = THeGraLAD(config)
    model.eval()

    # 创建测试数据
    batch_size = 2
    time_steps = 10
    num_features = 60
    num_edges = 100

    batch_data = {
        'node_features': torch.randn(batch_size, time_steps, num_features),
        'edge_index': torch.randint(0, time_steps * num_features, (2, num_edges)),
        'edge_weights': torch.rand(num_edges),
        'edge_types': torch.randint(0, 2, (num_edges,)),
        'timestamps': torch.arange(time_steps, dtype=torch.float32)
    }

    print("Input shapes:")
    for key, value in batch_data.items():
        print(f"  {key}: {value.shape if hasattr(value, 'shape') else len(value)}")

    try:
        # 前向传播
        with torch.no_grad():
            output = model(batch_data)

        print("\nOutput shapes:")
        for key, value in output.items():
            print(f"  {key}: {value.shape}")

        # 计算损失
        loss_dict = model.compute_loss(batch_data, output)
        print(f"\nLoss: {loss_dict['total_loss'].item():.4f}")

        # 异常检测
        anomaly_result = model.detect_anomalies(batch_data)
        print(f"Threshold: {anomaly_result['threshold']:.4f}")
        print(f"Anomaly rate: {anomaly_result['anomaly_predictions'].mean().item():.4f}")

        print("\n✅ 模型测试成功！所有组件正常工作。")
        return True

    except Exception as e:
        print(f"\n❌ 模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    test_model()