"""
增强版训练器 - 适配新的异常注入数据（使用同构编码器）- 修复版
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import time
import os
import json
from typing import Dict, List, Tuple, Optional
import warnings
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
from tqdm import tqdm

# 导入预处理和模型组件
from data.preprocessor import THeGraLDataProcessor
from data.data_loader import THeGraLDataLoader
from models.thegral_ad import THeGraLAD

# 导入增强版异常注入器
from anomaly_injector import prepare_enhanced_labeled_dataset


class AnomalyDetectionTrainer:
    """异常检测训练器 - 使用增强版异常注入数据和同构编码器（修复版）"""

    def __init__(self, config: Dict, gpu_id: Optional[int] = None):
        self.config = config
        self.gpu_id = gpu_id

        # 设备配置 - 支持指定GPU
        if gpu_id is not None and torch.cuda.is_available():
            if gpu_id < torch.cuda.device_count():
                self.device = torch.device(f'cuda:{gpu_id}')
                torch.cuda.set_device(gpu_id)

                # 显示GPU信息
                gpu_props = torch.cuda.get_device_properties(gpu_id)
                total_memory = gpu_props.total_memory / (1024 ** 3)
                allocated_memory = torch.cuda.memory_allocated(gpu_id) / (1024 ** 3)

                print(f"🎮 Using GPU {gpu_id}: {gpu_props.name}")
                print(f"📊 GPU {gpu_id} Memory: {allocated_memory:.2f}GB / {total_memory:.2f}GB")

                # 清理GPU内存
                torch.cuda.empty_cache()
            else:
                print(f"⚠️  GPU {gpu_id} not available, using default device")
                self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        else:
            self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))

        # 更新配置中的设备信息
        self.config['device'] = str(self.device)
        if self.gpu_id is not None:
            self.config['gpu_id'] = self.gpu_id

        # 训练参数
        self.epochs = config.get('epochs', 100)
        self.batch_size = config.get('batch_size', 1)
        self.learning_rate = config.get('learning_rate', 0.001)
        self.weight_decay = config.get('weight_decay', 1e-5)
        self.patience = config.get('patience', 10)
        self.gradient_clip = config.get('gradient_clip', 1.0)

        # 异常检测专用参数
        self.detection_weight = config.get('detection_weight', 2.0)

        # 保存路径
        self.save_dir = config.get('save_dir', './checkpoints')
        os.makedirs(self.save_dir, exist_ok=True)

        # 初始化组件
        self.data_loader = THeGraLDataLoader(config)
        self.data_processor = THeGraLDataProcessor(config)

        # 训练状态
        self.best_val_f1 = 0.0
        self.patience_counter = 0
        self.train_losses = []
        self.val_f1_scores = []

        # 添加调试模式
        self.debug = config.get('debug', False)

    def prepare_data_with_enhanced_anomalies(self, dataset_name: str, **kwargs) -> Dict:
        """数据准备流程 - 使用增强版异常注入"""
        print(f"🔄 Loading {dataset_name} dataset with enhanced anomaly injection on {self.device}...")

        if dataset_name.upper() == 'ICAD':
            # 1. 加载并注入异常 - 使用新的增强版函数
            file_path = kwargs.get('file_path', './data/datasets/icad/dataSet.csv')
            labeled_data = prepare_enhanced_labeled_dataset(file_path, self.config)

            # 2. 构造适配增强数据格式的原始数据
            raw_data = {
                'dataset_type': 'enhanced_split',  # 新的数据集类型
                'train_data': labeled_data['train_data'],
                'train_labels': labeled_data['train_labels'],
                'val_data': labeled_data['val_data'],
                'val_labels': labeled_data['val_labels'],
                'test_data': labeled_data['test_data'],
                'test_labels': labeled_data['test_labels'],
                'feature_names': labeled_data['feature_names']
            }
        else:
            # 其他数据集使用原有方式
            raw_data = self.data_loader.load_dataset(dataset_name, **kwargs)

        # 3. 数据预处理 - 使用增强版处理流程
        print("🔄 Processing enhanced data...")
        processed_data = self.data_processor.process_enhanced_pipeline(raw_data)

        # 4. 验证处理后的数据
        self._validate_processed_data(processed_data)

        # 5. 图质量报告
        graph_quality = processed_data['graph_quality']
        print(f"📊 Graph Quality Report:")
        print(f"   Static edges: {graph_quality['static_edges']}")
        print(f"   Components: {graph_quality['num_components']}")
        print(f"   Connectivity: {graph_quality['connectivity_percent']:.1f}%")
        print(f"   Quality score: {graph_quality['quality_score']}/100")

        if graph_quality['quality_issues']:
            print("⚠️  Quality Issues:")
            for issue in graph_quality['quality_issues']:
                print(f"   - {issue}")

        if graph_quality['recommendations']:
            print("💡 Recommendations:")
            for rec in graph_quality['recommendations']:
                print(f"   - {rec}")

        # 6. 增强异常分布报告
        self._report_enhanced_anomaly_distribution(processed_data)

        # 7. 创建数据加载器
        train_loader, val_loader, test_loader = self.data_loader.create_data_loaders(
            processed_data['train'],
            processed_data['val'],
            processed_data['test'],
            batch_size=1,
            num_workers=0
        )

        # 8. 更新配置中的特征数量
        self.config['num_features'] = processed_data['num_features']

        return {
            'processed_data': processed_data,
            'train_loader': train_loader,
            'val_loader': val_loader,
            'test_loader': test_loader
        }

    def _report_enhanced_anomaly_distribution(self, processed_data: Dict):
        """报告增强版异常分布情况"""
        print(f"📊 Enhanced Anomaly Distribution Report:")

        for split_name in ['train', 'val', 'test']:
            windows = processed_data[split_name]
            if windows:
                total_labels = []
                for window in windows:
                    if 'prediction_target' in window:
                        total_labels.append(window['prediction_target'].item())
                    elif 'labels' in window:
                        # 使用窗口中是否包含异常
                        window_labels = window['labels']
                        if hasattr(window_labels, 'numpy'):
                            window_labels = window_labels.numpy()
                        max_label = np.max(window_labels) if len(window_labels) > 0 else 0
                        total_labels.append(max_label)

                if total_labels:
                    anomaly_count = sum(total_labels)
                    total_count = len(total_labels)
                    anomaly_ratio = anomaly_count / total_count if total_count > 0 else 0

                    print(f"   {split_name.capitalize()} set: {anomaly_count}/{total_count} anomaly windows ({anomaly_ratio:.1%})")

                    # 显示异常类型分布（如果有多种异常类型）
                    if split_name != 'train':  # 训练集大部分是正常样本
                        print(f"     - Temporal anomaly patterns with spread effects")
                        print(f"     - Pattern types: cost_spike, efficiency_drop, supply_disruption, etc.")

    def _validate_processed_data(self, processed_data: Dict):
        """验证处理后的数据格式"""
        required_keys = ['train', 'val', 'test', 'num_features', 'static_graph']
        for key in required_keys:
            if key not in processed_data:
                raise ValueError(f"Missing key in processed_data: {key}")

        if len(processed_data['train']) == 0:
            raise ValueError("Training set is empty")

        sample = processed_data['train'][0]
        required_sample_keys = ['node_features', 'timestamps', 'edge_index', 'edge_weights', 'edge_types']
        for key in required_sample_keys:
            if key not in sample:
                raise ValueError(f"Missing key in sample: {key}")

        print(f"✅ Data validation passed on {self.device}")
        print(f"   Train samples: {len(processed_data['train'])}")
        print(f"   Val samples: {len(processed_data['val'])}")
        print(f"   Test samples: {len(processed_data['test'])}")
        print(f"   Features: {processed_data['num_features']}")

    def build_model(self, num_features: int):
        """构建模型并移动到指定设备"""
        self.config['num_features'] = num_features

        print(f"🏗️  Building model with {num_features} features on {self.device}...")

        # 验证模型配置
        if self.config['hidden_dim'] % self.config['num_attention_heads'] != 0:
            print(f"⚠️  Adjusting hidden_dim to be divisible by num_attention_heads")
            self.config['hidden_dim'] = (self.config['hidden_dim'] // self.config['num_attention_heads']) * self.config['num_attention_heads']

        # 确保使用同构编码器
        self.config['use_homogeneous_encoder'] = True

        model = THeGraLAD(self.config)

        # 移动到指定设备
        try:
            if self.gpu_id is not None and torch.cuda.is_available():
                torch.cuda.set_device(self.gpu_id)

            model = model.to(self.device)

            # 验证模型在正确设备上
            model_device = next(model.parameters()).device
            print(f"✅ Model successfully moved to {model_device}")

        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"❌ {self.device} out of memory, falling back to CPU")
                self.device = torch.device('cpu')
                self.config['device'] = 'cpu'
                model = model.to(self.device)
            else:
                raise e

        # 打印模型信息
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"📋 Model Info:")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        print(f"   Hidden dim: {self.config['hidden_dim']}")
        print(f"   Combined dim: {self.config['hidden_dim'] + self.config['time_encoding_dim']}")
        print(f"   Using: Homogeneous Encoder")
        print(f"   ODE enabled: {self.config.get('use_ode_solver', True)}")

        # 显示GPU内存使用
        if self.device.type == 'cuda':
            allocated = torch.cuda.memory_allocated(self.device.index) / (1024 ** 3)
            reserved = torch.cuda.memory_reserved(self.device.index) / (1024 ** 3)
            print(f"📊 GPU Memory after model loading:")
            print(f"   Allocated: {allocated:.2f}GB")
            print(f"   Reserved: {reserved:.2f}GB")

        return model

    def prepare_batch(self, batch_data) -> Dict:
        """准备单个批次数据，确保在正确设备上"""
        if isinstance(batch_data, dict):
            window_data = batch_data
        else:
            raise ValueError(f"Unexpected batch_data type: {type(batch_data)}")

        prepared_data = {}

        # 确保在正确的GPU上
        if self.device.type == 'cuda' and self.gpu_id is not None:
            torch.cuda.set_device(self.gpu_id)

        # 1. 节点特征处理
        node_features = window_data['node_features']
        if self.debug:
            print(f"Original node_features shape: {node_features.shape}")

        T, F = node_features.shape
        node_features = node_features.unsqueeze(0)  # [1, T, F]
        prepared_data['node_features'] = node_features.to(self.device, non_blocking=True)

        if self.debug:
            print(f"Prepared node_features shape: {prepared_data['node_features'].shape}")

        # 2. 时间戳
        timestamps = window_data['timestamps']
        prepared_data['timestamps'] = timestamps.to(self.device, non_blocking=True)

        # 3. 边信息处理
        edge_index = window_data['edge_index']
        edge_weights = window_data['edge_weights']
        edge_types = window_data['edge_types']

        if edge_index.size(1) == 0:
            if self.debug:
                print("⚠️  Empty edge_index detected, creating dummy edges")
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_weights = torch.empty(0, dtype=torch.float32)
            edge_types = torch.empty(0, dtype=torch.long)

        prepared_data['edge_index'] = edge_index.to(self.device, non_blocking=True)
        prepared_data['edge_weights'] = edge_weights.to(self.device, non_blocking=True)
        prepared_data['edge_types'] = edge_types.to(self.device, non_blocking=True)

        # 4. 标签处理
        if 'labels' in window_data:
            labels = window_data['labels']
            if len(labels.shape) == 1:
                labels = labels.unsqueeze(0)
            prepared_data['labels'] = labels.to(self.device, non_blocking=True)

        # 5. 重构目标处理
        if 'reconstruction_target' in window_data:
            recon_target = window_data['reconstruction_target']
            if len(recon_target.shape) == 2:
                recon_target = recon_target.unsqueeze(0)
            prepared_data['reconstruction_target'] = recon_target.to(self.device, non_blocking=True)
        else:
            prepared_data['reconstruction_target'] = prepared_data['node_features']

        # 6. 预测目标处理
        if 'prediction_target' in window_data:
            prepared_data['prediction_target'] = window_data['prediction_target'].to(self.device, non_blocking=True)

        if self.debug:
            print(f"📋 Batch preparation summary on {self.device}:")
            for key, value in prepared_data.items():
                if isinstance(value, torch.Tensor):
                    print(f"   {key}: {value.shape} on {value.device}")

        return prepared_data

    def compute_enhanced_loss(self, model, batch_data: Dict, model_output: Dict) -> Dict:
        """计算增强损失（修正版）- 修复F变量冲突问题"""

        # 1. 原有损失
        original_loss_dict = model.compute_loss(batch_data, model_output)

        # 2. 异常检测损失
        detection_loss = torch.tensor(0.0, device=self.device)

        if 'prediction_target' in batch_data or 'labels' in batch_data:
            try:
                # 获取异常分数
                detection_result = model.detect_anomalies(batch_data)
                predicted_scores = detection_result['anomaly_scores']  # [B, T, F]

                # 获取真实标签
                if 'prediction_target' in batch_data:
                    true_labels = batch_data['prediction_target']  # [B] or scalar
                    if true_labels.dim() == 0:
                        true_labels = true_labels.unsqueeze(0)  # Make it [1]
                elif 'labels' in batch_data:
                    window_labels = batch_data['labels']  # [B, T]
                    # 使用时间维度的最大值作为窗口标签
                    true_labels = torch.max(window_labels, dim=1)[0]  # [B]
                else:
                    true_labels = torch.zeros(predicted_scores.size(0), device=self.device)

                # 时间和特征维度聚合：取最大值作为窗口异常分数
                B, T, feat_dim = predicted_scores.shape  # 避免使用F变量名
                window_scores = torch.max(predicted_scores.view(B, -1), dim=1)[0]  # [B]

                # 确保维度匹配
                if true_labels.size(0) != window_scores.size(0):
                    min_size = min(true_labels.size(0), window_scores.size(0))
                    true_labels = true_labels[:min_size]
                    window_scores = window_scores[:min_size]

                # 计算BCE损失 - 使用完整的torch.nn.functional路径避免变量冲突
                if len(window_scores) > 0:
                    detection_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        window_scores,
                        true_labels.float()
                    )

            except Exception as e:
                if self.debug:
                    print(f"⚠️  Detection loss computation failed: {e}")
                    import traceback
                    traceback.print_exc()
                detection_loss = torch.tensor(0.0, device=self.device)

        # 3. 组合损失
        total_loss = (original_loss_dict['total_loss'] +
                      detection_loss * self.detection_weight)

        return {
            'total_loss': total_loss,
            'detection_loss': detection_loss,
            'detection_weight': self.detection_weight,
            **original_loss_dict
        }

    def train_epoch(self, model, train_loader: DataLoader, optimizer: optim.Optimizer) -> float:
        """训练一个epoch - 修正版"""
        model.train()  # 确保模型在训练模式
        total_loss = 0.0
        total_detection_loss = 0.0
        successful_batches = 0

        # 确保在正确的GPU上
        if self.device.type == 'cuda' and self.gpu_id is not None:
            torch.cuda.set_device(self.gpu_id)

        progress_bar = tqdm(train_loader, desc=f"Training on {self.device}", leave=False)

        for batch_idx, batch_data in enumerate(progress_bar):
            try:
                prepared_data = self.prepare_batch(batch_data)
                optimizer.zero_grad()

                # 确保模型在训练模式
                model.train()

                # 前向传播
                output = model(prepared_data)
                loss_dict = self.compute_enhanced_loss(model, prepared_data, output)
                loss = loss_dict['total_loss']

                if torch.isnan(loss) or torch.isinf(loss):
                    if self.debug:
                        print(f"⚠️  Invalid loss at batch {batch_idx}: {loss.item()}")
                    continue

                # 反向传播
                loss.backward()

                if self.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip)

                optimizer.step()

                total_loss += loss.item()
                total_detection_loss += loss_dict['detection_loss'].item()
                successful_batches += 1

                # 更新进度条
                progress_bar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'det_loss': f"{loss_dict['detection_loss'].item():.4f}",
                    'avg_loss': f"{total_loss / successful_batches:.4f}",
                    'gpu': f"{self.gpu_id}" if self.gpu_id is not None else "N/A"
                })

                # 定期清理GPU内存
                if self.device.type == 'cuda' and batch_idx % 10 == 0:
                    torch.cuda.empty_cache()

            except Exception as e:
                if self.debug:
                    print(f"⚠️  Batch {batch_idx} training error on {self.device}: {e}")
                    import traceback
                    traceback.print_exc()
                continue

        avg_loss = total_loss / max(successful_batches, 1)
        avg_detection_loss = total_detection_loss / max(successful_batches, 1)

        if successful_batches == 0:
            print(f"❌ No batches trained successfully on {self.device}!")
            return float('inf')

        if not self.debug:  # 只在非调试模式下显示
            print(f"   Average detection loss: {avg_detection_loss:.4f}")
        return avg_loss

    def validate_epoch(self, model, val_loader: DataLoader) -> Tuple[float, Dict]:
        """验证一个epoch"""
        model.eval()
        all_scores = []
        all_predictions = []
        all_labels = []
        total_loss = 0.0
        successful_batches = 0

        # 确保在正确的GPU上
        if self.device.type == 'cuda' and self.gpu_id is not None:
            torch.cuda.set_device(self.gpu_id)

        with torch.no_grad():
            progress_bar = tqdm(val_loader, desc=f"Validating on {self.device}", leave=False)

            for batch_idx, batch_data in enumerate(progress_bar):
                try:
                    prepared_data = self.prepare_batch(batch_data)

                    if self.device.type == 'cuda':
                        with torch.cuda.amp.autocast():
                            output = model(prepared_data)
                            loss_dict = model.compute_loss(prepared_data, output)
                            loss = loss_dict['total_loss']
                    else:
                        output = model(prepared_data)
                        loss_dict = model.compute_loss(prepared_data, output)
                        loss = loss_dict['total_loss']

                    if not (torch.isnan(loss) or torch.isinf(loss)):
                        total_loss += loss.item()
                        successful_batches += 1

                    detection_result = model.detect_anomalies(prepared_data)
                    scores = detection_result['anomaly_scores'].cpu().numpy()
                    predictions = detection_result['anomaly_predictions'].cpu().numpy()

                    if 'labels' in prepared_data:
                        labels = prepared_data['labels'].cpu().numpy()
                        B, T, feat_dim = scores.shape  # 避免使用F变量名
                        _, T_label = labels.shape

                        min_T = min(T, T_label)
                        scores = scores[:, :min_T, :]
                        predictions = predictions[:, :min_T, :]
                        labels = labels[:, :min_T]

                        time_scores = np.max(scores, axis=2)
                        time_predictions = np.max(predictions, axis=2)

                        all_scores.extend(time_scores.flatten())
                        all_predictions.extend(time_predictions.flatten())
                        all_labels.extend(labels.flatten())

                except Exception as e:
                    if self.debug:
                        print(f"⚠️  Validation batch {batch_idx} error on {self.device}: {e}")
                    continue

        avg_loss = total_loss / max(successful_batches, 1) if successful_batches > 0 else float('inf')

        # 计算指标
        metrics = self._calculate_metrics(all_scores, all_predictions, all_labels)
        return avg_loss, metrics

    def _calculate_metrics(self, all_scores, all_predictions, all_labels):
        """计算评估指标"""
        metrics = {}
        if len(all_labels) > 0 and len(all_predictions) > 0:
            try:
                min_len = min(len(all_scores), len(all_predictions), len(all_labels))
                if min_len > 0:
                    all_scores = np.array(all_scores[:min_len])
                    all_predictions = np.array(all_predictions[:min_len])
                    all_labels = np.array(all_labels[:min_len])

                    valid_mask = np.isfinite(all_scores) & np.isfinite(all_labels) & np.isfinite(all_predictions)
                    if valid_mask.sum() > 0:
                        all_labels = all_labels[valid_mask]
                        all_predictions = all_predictions[valid_mask]
                        all_scores = all_scores[valid_mask]

                        all_labels = (all_labels > 0.5).astype(int)
                        all_predictions = (all_predictions > 0.5).astype(int)

                        metrics['precision'] = precision_score(all_labels, all_predictions, zero_division=0)
                        metrics['recall'] = recall_score(all_labels, all_predictions, zero_division=0)
                        metrics['f1'] = f1_score(all_labels, all_predictions, zero_division=0)

                        if len(np.unique(all_labels)) > 1:
                            try:
                                metrics['auc'] = roc_auc_score(all_labels, all_scores)
                            except Exception:
                                metrics['auc'] = 0.0
                        else:
                            metrics['auc'] = 0.0
                    else:
                        metrics = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'auc': 0.0}
                else:
                    metrics = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'auc': 0.0}
            except Exception as e:
                if self.debug:
                    print(f"⚠️  Metrics calculation error: {e}")
                metrics = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'auc': 0.0}
        else:
            metrics = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'auc': 0.0}

        return metrics

    def evaluate(self, model, test_loader: DataLoader) -> Dict:
        """测试集评估"""
        model.eval()
        all_scores = []
        all_predictions = []
        all_labels = []

        if self.device.type == 'cuda' and self.gpu_id is not None:
            torch.cuda.set_device(self.gpu_id)

        with torch.no_grad():
            for batch_idx, batch_data in enumerate(tqdm(test_loader, desc=f"Testing on {self.device}")):
                try:
                    prepared_data = self.prepare_batch(batch_data)
                    detection_result = model.detect_anomalies(prepared_data)

                    scores = detection_result['anomaly_scores'].cpu().numpy()
                    predictions = detection_result['anomaly_predictions'].cpu().numpy()

                    if 'labels' in prepared_data:
                        labels = prepared_data['labels'].cpu().numpy()

                        B, T, feat_dim = scores.shape  # 避免使用F变量名
                        _, T_label = labels.shape

                        min_T = min(T, T_label)
                        scores = scores[:, :min_T, :]
                        predictions = predictions[:, :min_T, :]
                        labels = labels[:, :min_T]

                        time_scores = np.max(scores, axis=2)
                        time_predictions = np.max(predictions, axis=2)

                        all_scores.extend(time_scores.flatten())
                        all_predictions.extend(time_predictions.flatten())
                        all_labels.extend(labels.flatten())

                        if self.debug and batch_idx == 0:
                            print(f"📋 Evaluation on {self.device}:")
                            print(f"   Raw scores: {scores.shape}")
                            print(f"   Time scores: {time_scores.shape}")

                except Exception as e:
                    if self.debug:
                        print(f"⚠️  Test batch {batch_idx} error: {e}")
                    continue

        # 计算测试指标
        return self._calculate_metrics(all_scores, all_predictions, all_labels)

    def save_checkpoint(self, model, optimizer: optim.Optimizer, epoch: int, metrics: Dict, name: str):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'best_val_f1': self.best_val_f1,
            'device': str(self.device),
            'gpu_id': self.gpu_id,
            'detection_weight': self.detection_weight
        }

        path = os.path.join(self.save_dir, f'checkpoint_{name}.pt')
        torch.save(checkpoint, path)

    def save_results(self, results: Dict):
        """保存训练结果"""
        path = os.path.join(self.save_dir, 'training_results.json')

        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            elif isinstance(value, dict):
                serializable_results[key] = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                             for k, v in value.items()}
            else:
                serializable_results[key] = value

        with open(path, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        print(f"💾 Results saved to {path}")

    def plot_training_curves(self):
        """绘制训练曲线"""
        if len(self.train_losses) == 0:
            print("⚠️  No training data to plot")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        epochs = range(1, len(self.train_losses) + 1)
        ax1.plot(epochs, self.train_losses, label='Train Loss', color='blue')
        device_label = f'{self.device}' + (f' (GPU {self.gpu_id})' if self.gpu_id is not None else '')
        ax1.set_title(f'Training Loss - {device_label}')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)

        if len(self.val_f1_scores) > 0:
            ax2.plot(epochs, self.val_f1_scores, label='Validation F1', color='orange')
            ax2.axhline(y=self.best_val_f1, color='red', linestyle='--', label=f'Best F1: {self.best_val_f1:.4f}')
        ax2.set_title(f'Validation F1 Score - {device_label}')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('F1 Score')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()

        # 保存图片
        filename_suffix = f'_gpu{self.gpu_id}' if self.gpu_id is not None else ''
        path = os.path.join(self.save_dir, f'training_curves{filename_suffix}.png')
        plt.savefig(path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"📈 Training curves saved to {path}")

    def train(self, dataset_name: str, **kwargs) -> Dict:
        """完整训练流程 - 使用增强版异常注入数据"""
        print(f"🚀 Starting Enhanced THeGraL-AD training with Homogeneous Encoder on {dataset_name} using {self.device}")

        try:
            # 使用增强版异常注入的数据准备
            data_dict = self.prepare_data_with_enhanced_anomalies(dataset_name, **kwargs)
            train_loader = data_dict['train_loader']
            val_loader = data_dict['val_loader']
            test_loader = data_dict['test_loader']
            processed_data = data_dict['processed_data']

            # 构建模型
            model = self.build_model(processed_data['num_features'])

            # 优化器和调度器
            optimizer = optim.Adam(
                model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )

            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='max', factor=0.5, patience=5, verbose=True, min_lr=1e-6
            )

            # 训练循环
            print(f"🏃 Training for {self.epochs} epochs on {self.device}...")
            start_time = time.time()

            for epoch in range(self.epochs):
                epoch_start = time.time()

                train_loss = self.train_epoch(model, train_loader, optimizer)
                val_loss, val_metrics = self.validate_epoch(model, val_loader)

                scheduler.step(val_metrics['f1'])
                current_lr = optimizer.param_groups[0]['lr']

                self.train_losses.append(train_loss)
                self.val_f1_scores.append(val_metrics['f1'])

                epoch_time = time.time() - epoch_start

                # 显示GPU信息
                gpu_info = ""
                if self.device.type == 'cuda':
                    gpu_mem = torch.cuda.memory_allocated(self.device.index) / (1024 ** 3)
                    gpu_info = f", GPU{self.gpu_id}: {gpu_mem:.1f}GB"

                print(f"Epoch {epoch + 1:3d}/{self.epochs}: "
                      f"Train Loss: {train_loss:.4f}, "
                      f"Val Loss: {val_loss:.4f}, "
                      f"Val F1: {val_metrics['f1']:.4f}, "
                      f"Val AUC: {val_metrics['auc']:.4f}, "
                      f"LR: {current_lr:.2e}, "
                      f"Time: {epoch_time:.1f}s{gpu_info}")

                # 早停检查
                if val_metrics['f1'] > self.best_val_f1:
                    self.best_val_f1 = val_metrics['f1']
                    self.patience_counter = 0
                    self.save_checkpoint(model, optimizer, epoch, val_metrics, 'best')
                    print(f"💾 New best model saved (F1: {self.best_val_f1:.4f})")
                else:
                    self.patience_counter += 1
                    if self.patience_counter >= self.patience:
                        print(f"⏰ Early stopping triggered (patience: {self.patience})")
                        break

                if train_loss == float('inf') or np.isnan(train_loss):
                    print("❌ Training diverged, stopping...")
                    break

            training_time = time.time() - start_time
            print(f"✅ Training completed in {training_time:.2f} seconds on {self.device}")

            # 加载最佳模型进行测试
            best_checkpoint_path = os.path.join(self.save_dir, 'checkpoint_best.pt')
            if os.path.exists(best_checkpoint_path):
                print("📂 Loading best model for testing...")
                checkpoint = torch.load(best_checkpoint_path, map_location=self.device)
                model.load_state_dict(checkpoint['model_state_dict'])

            # 测试评估
            print(f"🧪 Evaluating on test set using {self.device}...")
            test_metrics = self.evaluate(model, test_loader)

            # 保存结果
            results = {
                'best_val_f1': self.best_val_f1,
                'test_metrics': test_metrics,
                'training_time': training_time,
                'total_epochs': epoch + 1,
                'device_used': str(self.device),
                'gpu_id': self.gpu_id,
                'detection_weight': self.detection_weight,
                'anomaly_ratio': self.config.get('anomaly_ratio', 0.08),
                'contamination_ratio': self.config.get('contamination_ratio', 0.02),
                'encoder_type': 'homogeneous',
                'use_ode_solver': self.config.get('use_ode_solver', True),
                'config': self.config,
                'graph_quality': processed_data['graph_quality']
            }

            self.save_results(results)
            self.plot_training_curves()

            return results

        except Exception as e:
            print(f"❌ Training failed on {self.device}: {e}")
            if self.debug:
                import traceback
                traceback.print_exc()
            raise


def get_enhanced_anomaly_detection_config():
    """获取增强版异常检测配置 - 使用同构编码器（修复版）"""

    config = {
        # ===================== 数据配置 =====================
        'data_dir': './data/datasets',
        'look_window': 12,  # 时间窗口大小
        'stride_window': 6,  # 滑动步长
        'missing_rate': 0.0,  # 缺失值比例

        # ===================== 增强异常注入配置 =====================
        'anomaly_ratio': 0.08,  # 验证集和测试集异常比例（8%）
        'contamination_ratio': 0.02,  # 训练集污染比例（2%）
        'temporal_spread': 3,  # 异常时序传播范围
        'detection_weight': 1.5,  # 异常检测损失权重（提高）
        'train_ratio': 0.6,  # 训练集比例
        'val_ratio': 0.2,  # 验证集比例
        'random_seed': 42,  # 随机种子确保可重现

        # ===================== 编码器配置 =====================
        'use_homogeneous_encoder': True,  # 强制使用同构编码器

        # ===================== NCDE模块配置 =====================
        'use_ode_solver': False,  # 暂时禁用ODE求解器，使用RNN回退
        'ode_method': 'euler',    # ODE求解方法
        'ode_rtol': 1e-3,        # 相对容差
        'ode_atol': 1e-4,        # 绝对容差

        # ===================== 图构建配置 =====================
        'correlation_threshold': 0.4,  # 相关性阈值
        'target_connectivity': 0.08,  # 目标连通性
        'use_multilevel_graph': True,  # 启用多层次图
        'use_causal_edges': False,  # 因果边（节省内存）
        'use_adaptive_threshold': True,  # 自适应阈值
        'target_static_edges': 250,  # 目标静态边数
        'max_static_edges': 300,  # 最大静态边数
        'min_static_edges': 220,  # 最小静态边数
        'decay_param': 0.5,  # 时间衰减参数

        # ===================== 模型架构配置 =====================
        'num_features': 60,  # 特征数量（将被自动更新）
        'hidden_dim': 96,  # 隐藏层维度（能被8整除）
        'time_encoding_dim': 24,  # 时间编码维度
        'num_edge_types': 2,  # 边类型数量
        'num_attention_heads': 8,  # 注意力头数
        'ode_hidden_dim': 48,  # ODE隐藏维度
        'decoder_layers': 2,  # 解码器层数
        'dropout': 0.15,  # Dropout比例

        # ===================== 损失函数配置 =====================
        'lambda1': 1.5,  # 重构损失权重（增强）
        'lambda2': 1.0,  # 预测损失权重（增强）
        'lambda3': 0.02,  # L2正则化权重
        'alpha': 0.7,  # 重构误差权重（偏向重构）
        'beta': 0.3,  # 预测误差权重

        # ===================== 训练配置 =====================
        'epochs': 100,  # 训练轮数
        'batch_size': 1,  # 批大小（图数据建议为1）
        'learning_rate': 0.0008,  # 学习率（降低以提高稳定性）
        'weight_decay': 1e-5,  # 权重衰减
        'patience': 30,  # 早停耐心
        'gradient_clip': 1.0,  # 梯度裁剪

        # ===================== 系统配置 =====================
        'device': 'cuda',  # 设备类型
        'use_checkpoint': True,  # 梯度检查点（节省内存）
        'checkpoint_threshold': 1e6,  # 检查点阈值
        'save_dir': './checkpoints',  # 保存目录
        'debug': False,  # 调试模式（关闭以减少输出）

        # ===================== 数据加载配置 =====================
        'num_workers': 0,  # 数据加载工作进程数
        'pin_memory': True,  # 固定内存（GPU加速）
    }

    return config


def get_simplified_config():
    """获取简化配置（用于快速测试）"""
    config = get_enhanced_anomaly_detection_config()

    # 简化设置
    config['use_ode_solver'] = False  # 禁用ODE
    config['debug'] = False           # 减少调试输出
    config['epochs'] = 80             # 减少训练轮数用于测试
    config['patience'] = 20           # 减少早停耐心

    return config


def main_homogeneous_anomaly_detection_gpu1():
    """同构编码器异常检测训练主函数"""

    # 获取增强配置
    config = get_enhanced_anomaly_detection_config()

    # 创建异常检测训练器
    trainer = AnomalyDetectionTrainer(config, gpu_id=1)

    print(f"\n{'=' * 80}")
    print(f"🎮 Enhanced Anomaly Detection with Homogeneous Encoder on GPU 1")
    print(f"🔧 Encoder type: Homogeneous (all features treated equally)")
    print(f"📊 Anomaly injection ratio: {config['anomaly_ratio']:.1%}")
    print(f"🏭 Train contamination: {config['contamination_ratio']:.1%}")
    print(f"⏰ Temporal spread: {config['temporal_spread']} steps")
    print(f"🎯 Detection loss weight: {config['detection_weight']}")
    print(f"🔬 ODE solver: {'Enabled' if config['use_ode_solver'] else 'Disabled (RNN fallback)'}")
    print(f"🏗️  Model dimensions: Hidden={config['hidden_dim']}, Time={config['time_encoding_dim']}")
    print(f"📊 Graph settings: Edges={config['target_static_edges']}, Window={config['look_window']}")
    print(f"🎛️  Training: Epochs={config['epochs']}, LR={config['learning_rate']}, Patience={config['patience']}")
    print(f"{'=' * 80}")

    try:
        # 设置保存目录
        dataset_save_dir = os.path.join(config['save_dir'], 'icad_homogeneous_anomaly_detection_gpu1')
        trainer.config['save_dir'] = dataset_save_dir
        trainer.save_dir = dataset_save_dir
        os.makedirs(dataset_save_dir, exist_ok=True)

        # 显示配置摘要
        print(f"📋 Configuration Summary:")
        key_configs = ['use_homogeneous_encoder', 'use_ode_solver', 'anomaly_ratio', 'contamination_ratio',
                       'temporal_spread', 'detection_weight', 'hidden_dim', 'time_encoding_dim',
                       'target_static_edges', 'learning_rate', 'epochs', 'lambda1', 'lambda2']
        for key in key_configs:
            print(f"   {key}: {config[key]}")

        # 开始训练
        results = trainer.train(
            dataset_name='ICAD',
            file_path='./data/datasets/icad/dataSet.csv'
        )

        print(f"\n✅ Homogeneous Encoder Anomaly Detection Training Completed!")
        print(f"📊 Final Results:")
        print(f"   Encoder type: {results['encoder_type']}")
        print(f"   ODE solver used: {results['use_ode_solver']}")
        print(f"   Best validation F1: {results['best_val_f1']:.4f}")
        print(f"   Test Precision: {results['test_metrics']['precision']:.4f}")
        print(f"   Test Recall: {results['test_metrics']['recall']:.4f}")
        print(f"   Test F1: {results['test_metrics']['f1']:.4f}")
        print(f"   Test AUC: {results['test_metrics']['auc']:.4f}")
        print(f"   Training time: {results['training_time']:.2f} seconds")
        print(f"   Total epochs: {results['total_epochs']}")
        print(f"   Device used: {results['device_used']}")
        print(f"   Anomaly ratio: {results['anomaly_ratio']:.1%}")
        print(f"   Contamination ratio: {results['contamination_ratio']:.1%}")
        print(f"   Detection weight: {results['detection_weight']}")

        # 显示保存位置
        print(f"\n💾 Results saved to: {dataset_save_dir}")
        print(f"   - Model checkpoint: checkpoint_best.pt")
        print(f"   - Training results: training_results.json")
        print(f"   - Training curves: training_curves_gpu1.png")

    except Exception as e:
        print(f"❌ Error in homogeneous anomaly detection training: {e}")
        import traceback
        traceback.print_exc()


def main_simplified_anomaly_detection_gpu1():
    """简化版异常检测训练主函数（用于快速测试）"""

    # 获取简化配置
    config = get_simplified_config()

    # 创建异常检测训练器
    trainer = AnomalyDetectionTrainer(config, gpu_id=1)

    print(f"\n{'=' * 80}")
    print(f"🎮 Simplified Anomaly Detection Training on GPU 1")
    print(f"🔧 ODE solver: {'Enabled' if config['use_ode_solver'] else 'Disabled (RNN fallback)'}")
    print(f"🏭 Epochs: {config['epochs']} (reduced for testing)")
    print(f"📊 Debug mode: {config['debug']}")
    print(f"{'=' * 80}")

    try:
        # 设置保存目录
        dataset_save_dir = os.path.join(config['save_dir'], 'icad_simplified_training_gpu1')
        trainer.config['save_dir'] = dataset_save_dir
        trainer.save_dir = dataset_save_dir
        os.makedirs(dataset_save_dir, exist_ok=True)

        # 开始训练
        results = trainer.train(
            dataset_name='ICAD',
            file_path='./data/datasets/icad/dataSet.csv'
        )

        print(f"\n✅ Simplified Training Completed!")
        print(f"📊 Results: F1={results['test_metrics']['f1']:.4f}, AUC={results['test_metrics']['auc']:.4f}")

    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 选择运行模式
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == 'simplified':
        main_simplified_anomaly_detection_gpu1()
    else:
        main_homogeneous_anomaly_detection_gpu1()