"""
WADI数据集训练脚本（简化版）
直接使用真实标签，不需要异常注入
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import time
import os
import json
from typing import Dict, Tuple
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt

# 导入数据处理组件
from data.preprocessor import THeGraLDataProcessor
from data.unified_data_loader import UnifiedDataLoader
from models.thegral_ad import THeGraLAD


class WADITrainer:
    """WADI数据集专用训练器"""
    
    def __init__(self, config: Dict, gpu_id: int = None):
        self.config = config
        self.gpu_id = gpu_id
        
        # 设备配置
        if gpu_id is not None and torch.cuda.is_available():
            if gpu_id < torch.cuda.device_count():
                self.device = torch.device(f'cuda:{gpu_id}')
                torch.cuda.set_device(gpu_id)
                print(f"🎮 Using GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}")
            else:
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"📍 Device: {self.device}")
        
        # 训练参数
        self.epochs = config.get('epochs', 100)
        self.batch_size = config.get('batch_size', 1)
        self.learning_rate = config.get('learning_rate', 0.001)
        self.weight_decay = config.get('weight_decay', 1e-5)
        self.patience = config.get('patience', 20)
        self.gradient_clip = config.get('gradient_clip', 1.0)
        
        # 保存路径
        self.save_dir = config.get('save_dir', './checkpoints/wadi')
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 初始化组件
        self.data_loader = UnifiedDataLoader(config)
        self.data_processor = THeGraLDataProcessor(config)
        
        # 训练状态
        self.best_val_f1 = 0.0
        self.patience_counter = 0
        self.train_losses = []
        self.val_f1_scores = []
    
    def prepare_data(self, dataset_name: str, **kwargs) -> Dict:
        """准备WADI数据"""
        print(f"🔄 Loading {dataset_name} dataset...")
        
        # 加载原始数据
        raw_data = self.data_loader.load_dataset(dataset_name, **kwargs)
        
        # 对于快速测试，减少数据量
        if self.config.get('quick_test', False):
            print("⚡ Quick test mode: using subset of data...")
            subset_size = 1000  # 从10000减到1000
            raw_data['train_data'] = raw_data['train_data'][:subset_size]
            raw_data['train_labels'] = raw_data['train_labels'][:subset_size]
            raw_data['test_data'] = raw_data['test_data'][:subset_size]
            raw_data['test_labels'] = raw_data['test_labels'][:subset_size]
        
        print(f"📊 Data loaded:")
        print(f"   Train samples: {raw_data['train_data'].shape[0]}")
        print(f"   Test samples: {raw_data['test_data'].shape[0]}")
        print(f"   Features: {raw_data['train_data'].shape[1]}")
        
        # 数据预处理
        print("🔄 Processing data...")
        processed_data = self.data_processor.process_split_dataset(
            raw_data['train_data'], raw_data['train_labels'],
            raw_data['test_data'], raw_data['test_labels']
        )
        
        # 验证数据
        print(f"✅ Data processing completed:")
        print(f"   Train windows: {len(processed_data['train'])}")
        print(f"   Val windows: {len(processed_data['val'])}")
        print(f"   Test windows: {len(processed_data['test'])}")
        
        # 创建数据加载器
        from torch.utils.data import DataLoader
        
        def collate_fn(batch):
            # batch是一个列表，每个元素是一个字典
            return batch[0] if len(batch) == 1 else batch
        
        def create_loader(windows, batch_size):
            if len(windows) == 0:
                return None
            return DataLoader(
                windows,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_fn
            )
        
        train_loader = create_loader(processed_data['train'], self.batch_size)
        val_loader = create_loader(processed_data['val'], self.batch_size)
        test_loader = create_loader(processed_data['test'], self.batch_size)
        
        # 更新配置
        self.config['num_features'] = processed_data['num_features']
        
        return {
            'processed_data': processed_data,
            'train_loader': train_loader,
            'val_loader': val_loader,
            'test_loader': test_loader
        }
    
    def build_model(self, num_features: int):
        """构建模型
        
        Args:
            num_features: 原始数据的特征数量（将被视为节点数量）
        """
        # 简化方案：使用少量节点，每个节点有多个特征
        # 这样可以避免NCDE处理器的维度问题
        # 我们将128个特征分组为16个节点，每个节点8个特征
        nodes_per_group = 16
        features_per_node = num_features // nodes_per_group
        
        self.config['input_dim'] = features_per_node  # 每个节点的特征维度
        # 不要把num_nodes传给config，因为ModelConfig不接受它
        
        print(f"   Grouping {num_features} features into {nodes_per_group} nodes")
        print(f"   Each node has {features_per_node} features")
        
        print(f"🏗️  Building model with {num_features} nodes (1 feature per node)...")
        
        # 确保hidden_dim能被num_heads整除
        if self.config['hidden_dim'] % self.config['num_heads'] != 0:
            self.config['hidden_dim'] = (
                self.config['hidden_dim'] // self.config['num_heads']
            ) * self.config['num_heads']
            print(f"⚙️  Adjusted hidden_dim to {self.config['hidden_dim']}")
        
        model = THeGraLAD(self.config)
        model = model.to(self.device)
        
        total_params = sum(p.numel() for p in model.parameters())
        print(f"📋 Model parameters: {total_params:,}")
        
        return model
    
    def prepare_batch(self, batch_data) -> Dict:
        """准备批次数据"""
        prepared_data = {}
        
        # 节点特征 [T, F] -> [1, T, N, F_per_node]
        # 模型期望 [B, T, N, F]
        # 我们将128个特征分组为16个节点，每个节点8个特征
        node_features = batch_data['node_features']  # [T, F]
        T, total_features = node_features.shape
        
        nodes_per_group = 16
        features_per_node = total_features // nodes_per_group
        
        # 重塑为 [T, N, F_per_node]
        node_features = node_features.view(T, nodes_per_group, features_per_node)
        # 添加batch维度 [1, T, N, F_per_node]
        node_features = node_features.unsqueeze(0)
        prepared_data['node_features'] = node_features.to(self.device)
        
        # 时间戳
        prepared_data['timestamps'] = batch_data['timestamps'].unsqueeze(0).to(self.device)  # [1, T]
        
        # 边信息 - 只使用静态边（空间边）
        edge_index = batch_data['edge_index']
        edge_weights = batch_data['edge_weights']
        edge_types = batch_data['edge_types']
        
        # 过滤边索引：现在节点数是nodes_per_group
        valid_mask = (edge_index[0] < nodes_per_group) & (edge_index[1] < nodes_per_group)
        edge_index = edge_index[:, valid_mask]
        edge_weights = edge_weights[valid_mask]
        edge_types = edge_types[valid_mask]
        
        prepared_data['edge_index'] = edge_index.to(self.device)
        prepared_data['edge_weights'] = edge_weights.to(self.device)
        prepared_data['edge_types'] = edge_types.to(self.device)
        
        # 邻接矩阵 - 从边索引构建
        adjacency_matrix = torch.zeros(nodes_per_group, nodes_per_group)
        if edge_index.shape[1] > 0:
            adjacency_matrix[edge_index[0], edge_index[1]] = edge_weights
        prepared_data['adjacency_matrix'] = adjacency_matrix.to(self.device)
        
        # 标签
        if 'labels' in batch_data:
            labels = batch_data['labels']
            if len(labels.shape) == 1:
                labels = labels.unsqueeze(0)
            prepared_data['labels'] = labels.to(self.device)
        
        # 重构目标
        if 'reconstruction_target' in batch_data:
            recon_target = batch_data['reconstruction_target']
            if len(recon_target.shape) == 2:
                recon_target = recon_target.view(T, nodes_per_group, features_per_node).unsqueeze(0)
            prepared_data['reconstruction_target'] = recon_target.to(self.device)
        else:
            prepared_data['reconstruction_target'] = prepared_data['node_features']
        
        return prepared_data
    
    def train_epoch(self, model, train_loader, optimizer):
        """训练一个epoch"""
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_data in tqdm(train_loader, desc="Training", leave=False):
            try:
                prepared_data = self.prepare_batch(batch_data)
                optimizer.zero_grad()
                
                # 前向传播
                output = model(prepared_data)
                loss_dict = model.compute_enhanced_loss(prepared_data, output)
                loss = loss_dict['total_loss']
                
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                
                # 反向传播
                loss.backward()
                
                if self.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip)
                
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
            except Exception as e:
                print(f"⚠️  Batch error: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        return total_loss / max(num_batches, 1)
    
    def validate_epoch(self, model, val_loader):
        """验证一个epoch"""
        model.eval()
        all_scores = []
        all_predictions = []
        all_labels = []
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_data in tqdm(val_loader, desc="Validating", leave=False):
                try:
                    prepared_data = self.prepare_batch(batch_data)
                    
                    # 计算损失
                    output = model(prepared_data)
                    loss_dict = model.compute_enhanced_loss(prepared_data, output)
                    loss = loss_dict['total_loss']
                    
                    if not (torch.isnan(loss) or torch.isinf(loss)):
                        total_loss += loss.item()
                        num_batches += 1
                    
                    # 异常检测
                    detection_result = model.detect_anomalies(prepared_data)
                    scores = detection_result['anomaly_scores'].cpu().numpy()
                    predictions = detection_result['anomaly_predictions'].cpu().numpy()
                    
                    if 'labels' in prepared_data:
                        labels = prepared_data['labels'].cpu().numpy()
                        
                        # 聚合到时间维度
                        time_scores = np.max(scores, axis=2)
                        time_predictions = np.max(predictions, axis=2)
                        
                        all_scores.extend(time_scores.flatten())
                        all_predictions.extend(time_predictions.flatten())
                        all_labels.extend(labels.flatten())
                
                except Exception as e:
                    continue
        
        avg_loss = total_loss / max(num_batches, 1)
        metrics = self._calculate_metrics(all_scores, all_predictions, all_labels)
        
        return avg_loss, metrics
    
    def _calculate_metrics(self, scores, predictions, labels):
        """计算评估指标"""
        metrics = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'auc': 0.0}
        
        if len(labels) > 0 and len(predictions) > 0:
            try:
                scores = np.array(scores)
                predictions = np.array(predictions)
                labels = np.array(labels)
                
                # 过滤有效值
                valid_mask = np.isfinite(scores) & np.isfinite(labels)
                if valid_mask.sum() > 0:
                    labels = (labels[valid_mask] > 0.5).astype(int)
                    predictions = (predictions[valid_mask] > 0.5).astype(int)
                    scores = scores[valid_mask]
                    
                    metrics['precision'] = precision_score(labels, predictions, zero_division=0)
                    metrics['recall'] = recall_score(labels, predictions, zero_division=0)
                    metrics['f1'] = f1_score(labels, predictions, zero_division=0)
                    
                    if len(np.unique(labels)) > 1:
                        metrics['auc'] = roc_auc_score(labels, scores)
            except Exception as e:
                print(f"⚠️  Metrics calculation error: {e}")
        
        return metrics
    
    def save_checkpoint(self, model, optimizer, epoch, metrics):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'best_val_f1': self.best_val_f1
        }
        
        path = os.path.join(self.save_dir, 'checkpoint_best.pt')
        torch.save(checkpoint, path)
    
    def plot_curves(self):
        """绘制训练曲线"""
        if len(self.train_losses) == 0:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        ax1.plot(epochs, self.train_losses, 'b-', label='Train Loss')
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        if len(self.val_f1_scores) > 0:
            ax2.plot(epochs, self.val_f1_scores, 'orange', label='Val F1')
            ax2.axhline(y=self.best_val_f1, color='r', linestyle='--', 
                       label=f'Best: {self.best_val_f1:.4f}')
        ax2.set_title('Validation F1 Score')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('F1')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'training_curves.png'), dpi=300)
        plt.close()
    
    def train(self, dataset_name: str, **kwargs):
        """完整训练流程"""
        print(f"\n{'='*80}")
        print(f"🚀 Training THeGraL-AD on {dataset_name}")
        print(f"{'='*80}\n")
        
        # 准备数据
        data_dict = self.prepare_data(dataset_name, **kwargs)
        train_loader = data_dict['train_loader']
        val_loader = data_dict['val_loader']
        test_loader = data_dict['test_loader']
        processed_data = data_dict['processed_data']
        
        # 构建模型
        model = self.build_model(processed_data['num_features'])
        
        # 优化器
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5, verbose=True
        )
        
        # 训练循环
        print(f"\n🏃 Training for {self.epochs} epochs...\n")
        start_time = time.time()
        
        for epoch in range(self.epochs):
            epoch_start = time.time()
            
            train_loss = self.train_epoch(model, train_loader, optimizer)
            val_loss, val_metrics = self.validate_epoch(model, val_loader)
            
            scheduler.step(val_metrics['f1'])
            
            self.train_losses.append(train_loss)
            self.val_f1_scores.append(val_metrics['f1'])
            
            epoch_time = time.time() - epoch_start
            
            print(f"Epoch {epoch+1:3d}/{self.epochs}: "
                  f"Loss={train_loss:.4f}, "
                  f"Val F1={val_metrics['f1']:.4f}, "
                  f"Val AUC={val_metrics['auc']:.4f}, "
                  f"Time={epoch_time:.1f}s")
            
            # 保存最佳模型
            if val_metrics['f1'] > self.best_val_f1:
                self.best_val_f1 = val_metrics['f1']
                self.patience_counter = 0
                self.save_checkpoint(model, optimizer, epoch, val_metrics)
                print(f"💾 New best model saved (F1: {self.best_val_f1:.4f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"⏰ Early stopping at epoch {epoch+1}")
                    break
        
        training_time = time.time() - start_time
        print(f"\n✅ Training completed in {training_time:.2f}s")
        
        # 加载最佳模型进行测试
        best_checkpoint_path = os.path.join(self.save_dir, 'checkpoint_best.pt')
        if os.path.exists(best_checkpoint_path):
            print("📂 Loading best model for testing...")
            best_checkpoint = torch.load(best_checkpoint_path)
            model.load_state_dict(best_checkpoint['model_state_dict'])
        else:
            print("⚠️  No best checkpoint found, using final model...")
        
        # 测试评估
        print("\n🧪 Evaluating on test set...")
        _, test_metrics = self.validate_epoch(model, test_loader)
        
        # 保存结果
        results = {
            'best_val_f1': self.best_val_f1,
            'test_metrics': test_metrics,
            'training_time': training_time,
            'total_epochs': epoch + 1,
            'config': self.config
        }
        
        with open(os.path.join(self.save_dir, 'training_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        self.plot_curves()
        
        return results


def get_wadi_config(quick_test=False):
    """获取WADI配置"""
    config = {
        'data_dir': './data/datasets',
        'look_window': 4 if quick_test else 12,  # 快速测试用更小的窗口
        'stride_window': 2 if quick_test else 6,
        'correlation_threshold': 0.4,
        'target_static_edges': 100 if quick_test else 300,  # 减少边数
        'use_multilevel_graph': True,
        'use_adaptive_threshold': True,
        'quick_test': quick_test,
        
        # 模型配置
        'input_dim': 128,
        'hidden_dim': 64 if quick_test else 128,  # 快速测试用更小的模型
        'num_layers': 1 if quick_test else 3,
        'num_heads': 4 if quick_test else 8,
        
        'continuous_dim': 48 if quick_test else 64,
        'discrete_dim': 24 if quick_test else 32,
        'node_type_embedding_dim': 24 if quick_test else 32,
        
        'temporal_decay': 0.9,
        'gate_threshold': 0.5,
        'max_temporal_distance': 3,
        'num_edge_types': 2,
        'enable_dynamic_evolution': True,
        'edge_attr_dim': 24 if quick_test else 32,
        
        'solver': 'euler',
        'rtol': 1e-3,
        'atol': 1e-4,
        'ode_hidden_dim': 48 if quick_test else 64,
        'interpolation_method': 'cubic',
        'use_adaptive_control': True,
        'temporal_context_dim': 24 if quick_test else 32,
        'gradient_clip_value': 1.0,
        'enable_checkpointing': True,
        'enable_rnn_fallback': True,
        'rnn_type': 'LSTM',
        
        'attention_dropout': 0.15,
        'use_positional_encoding': True,
        'use_temporal_encoding': True,
        'attention_fusion_strategy': 'learned_weighted',
        
        'decoder_layers': 2,
        'decoder_dropout': 0.15,
        'decoder_coordination': 'independent',
        'reconstruction_layers': 2 if quick_test else 3,
        'reconstruction_dropout': 0.15,
        'prediction_layers': 2 if quick_test else 3,
        'prediction_dropout': 0.15,
        'prediction_horizon': 1,
        
        'reconstruction_weight': 0.7,
        'prediction_weight': 0.3,
        'temporal_consistency_weight': 0.1,
        'coordination_weight': 0.1,
        
        'kde_bandwidth_method': 'scott',
        'kde_kernel': 'gaussian',
        'anomaly_percentile': 95.0,
        
        'l2_regularization': 1e-5,
        'learning_rate': 0.001,
        'batch_size': 1,
        'max_epochs': 3 if quick_test else 100,  # 快速测试只跑3个epoch
        'early_stopping_patience': 2 if quick_test else 20,
        
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'dtype': 'float32',
        'random_seed': 42,
        'deterministic': True,
        
        # 训练器专用参数（不传给ModelConfig）
        'epochs': 3 if quick_test else 100,
        'weight_decay': 1e-5,
        'patience': 2 if quick_test else 20,
        'gradient_clip': 1.0,
        'save_dir': './checkpoints/wadi',
    }
    
    return config


def main():
    """主函数"""
    import sys
    
    quick_test = len(sys.argv) > 1 and sys.argv[1] == 'quick'
    
    if quick_test:
        print("🚀 Running in QUICK TEST mode\n")
    
    config = get_wadi_config(quick_test)
    
    gpu_id = 0 if torch.cuda.is_available() else None
    trainer = WADITrainer(config, gpu_id=gpu_id)
    
    results = trainer.train(
        dataset_name='WADI',
        data_dir='./data/datasets'
    )
    
    print(f"\n{'='*80}")
    print("✅ Training Completed!")
    print(f"{'='*80}")
    print(f"📊 Test Results:")
    print(f"   Precision: {results['test_metrics']['precision']:.4f}")
    print(f"   Recall:    {results['test_metrics']['recall']:.4f}")
    print(f"   F1 Score:  {results['test_metrics']['f1']:.4f}")
    print(f"   AUC:       {results['test_metrics']['auc']:.4f}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
