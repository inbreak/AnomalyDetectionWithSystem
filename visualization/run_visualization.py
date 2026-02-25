# run_visualization_fixed.py
"""
修复后的网络可视化运行脚本
"""

from data.data_loader import THeGraLDataLoader
from data.preprocessor import THeGraLDataProcessor
from visualization_network import NetworkVisualizer

# 重新运行数据处理（或使用之前的结果）
config = {
    'look_window': 20,
    'stride_window': 1,
    'missing_rate': 0.0,
    'correlation_threshold': 0.3,
    'normalization_method': 'standard',
    'decay_param': 1.0,
    'data_dir': './data/datasets'
}

loader = THeGraLDataLoader(config)
processor = THeGraLDataProcessor(config)

# 加载数据
raw_data = loader.load_dataset('ICAD', file_path='../data/datasets/icad/dataSet.csv')
processed_data = processor.process_complete_pipeline(raw_data)

# 创建可视化器
visualizer = NetworkVisualizer(figsize=(15, 10))

# ✅ 安全的特征名称生成
num_features = processed_data['num_features']
print(f"数据集特征数量: {num_features}")

# 根据您的ICAD数据集创建完整的特征名称列表
icad_feature_names = [
    'DeliveryCostIncreaseRate', 'CustomsCostIncreaseRate', 'TransportEfficiency',
    'WarehouseAccuracy', 'SupplyChainTiers', 'ForceMajeureRisk', 'MarketShare',
    'KeyChainRatio', 'SmartDeliveryRatio', 'NetworkCoverage', 'QualifiedGoodsRate',
    'IntactWarehouseRate', 'GlobalValueChainShare', 'ImportDependency', 'EmergencyResponse',
    'DistributorCoverage', 'FacilityOwnershipRatio', 'NodeInformatization', 'CustomsDelayRate',
    'CustomerSatisfaction_x', 'InformationTransparency', 'DataErrorRate', 'ComplianceViolationCount',
    'RegulatoryNonComplianceCount', 'InformationSystemSecurity', 'KnowledgeDeficiencyIncidents',
    'IntellectualPropertyViolations', 'OrderFulfillmentRate', 'InventoryTurnoverRate', 'OrderAccuracyRate',
    'GoodsIntegrityRate', 'CustomsClearanceEfficiency', 'SettlementCycle', 'SystemRecoveryTime',
    'CollaborationEffectiveness', 'InformationSharingLevel', 'ImportValueChainRatio', 'DemandForecastAccuracy',
    'PESTEnvironmentIndex', 'PolicyAdjustmentImpact', 'CustomerSatisfaction_y', 'DataRefreshRate',
    'SelfSufficiencyRate', 'RevenueToCurrentAssets', 'InternalTransactionRatio', 'DigitalTransactionRatio',
    'CrossBorderTransactionRatio', 'RDCapitalToTotalFunding', 'AvgProfitToAvgOccupiedCapital', 'StorageCostRatio',
    'CapitalTurnoverRate', 'TransactionSuccessRate', 'CustomerSatisfaction', 'TransactionNodeCoverage',
    'TransactionSynergyEfficiency', 'InternalFundingRatio', 'RevenueToTotalAssets', 'CrossBorderTransactionShare',
    'CapitalCostBenefitRatio', 'ImportShareRatio', 'ExchangeRateLevel'
]

# ✅ 确保特征名称列表长度匹配
if len(icad_feature_names) >= num_features:
    feature_names = icad_feature_names[:num_features]
else:
    # 如果预定义名称不够，补充通用名称
    feature_names = icad_feature_names + [f'Feature_{i}' for i in range(len(icad_feature_names), num_features)]

print(f"生成特征名称数量: {len(feature_names)}")

# 选择要显示的特征名称（避免图太拥挤）
display_features = min(20, len(feature_names))  # 最多显示20个
selected_feature_names = feature_names[:display_features]

print("开始绘制网络图...")

# 1. 绘制静态图
print("1. 绘制静态相关性网络...")
try:
    visualizer.plot_static_graph(processed_data, selected_feature_names,
                                 save_path='icad_static_network.png')
except Exception as e:
    print(f"绘制静态图时出错: {e}")
    # 使用更简单的名称重试
    simple_names = [f'F{i}' for i in range(display_features)]
    visualizer.plot_static_graph(processed_data, simple_names,
                                 save_path='icad_static_network.png')

# 2. 选择一个时间窗口
if len(processed_data['train']) > 0:
    sample_window = processed_data['train'][0]
    print(f"选择的时间窗口形状: {sample_window['node_features'].shape}")

    # 3. 绘制时间步网络
    print("2. 绘制时间步网络...")
    try:
        visualizer.plot_temporal_graph(sample_window, time_step=0,
                                       feature_names=selected_feature_names,
                                       save_path='icad_temporal_network.png')
    except Exception as e:
        print(f"绘制时间图时出错: {e}")
        # 使用None作为备选方案
        visualizer.plot_temporal_graph(sample_window, time_step=0,
                                       feature_names=None,
                                       save_path='icad_temporal_network.png')

    # 4. 绘制时间演化
    print("3. 绘制时间演化...")
    try:
        time_steps = [0, 5, 10, 15]
        visualizer.plot_temporal_evolution(sample_window, time_steps,
                                           selected_feature_names,
                                           save_path='icad_network_evolution.png')
    except Exception as e:
        print(f"绘制演化图时出错: {e}")
        visualizer.plot_temporal_evolution(sample_window, time_steps,
                                           None,
                                           save_path='icad_network_evolution.png')

    # 5. 交互式网络图
    print("4. 创建交互式网络...")
    try:
        visualizer.plot_interactive_network(sample_window, time_step=0,
                                            feature_names=selected_feature_names)
    except ImportError:
        print("请安装plotly以使用交互式功能: pip install plotly")
    except Exception as e:
        print(f"创建交互式图时出错: {e}")
        try:
            visualizer.plot_interactive_network(sample_window, time_step=0,
                                                feature_names=None)
        except Exception as e2:
            print(f"交互式图创建完全失败: {e2}")

else:
    print("没有可用的训练数据窗口")

print("网络可视化完成！")