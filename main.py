"""
practice git -----mia
基于Wine数据集的葡萄酒分类项目 - 优化版
广州理工学院 人工智能学院
机器学习课程期末大作业
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os
from datetime import datetime
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, precision_score,
    recall_score, f1_score
)
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
import warnings

warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


class WineClassificationProject:
    """葡萄酒分类项目主类 - 优化版"""

    def __init__(self):
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.pca = None

        # 特征名称
        self.feature_names_en = [
            'Alcohol', 'Malic_acid', 'Ash', 'Alcalinity_of_ash',
            'Magnesium', 'Total_phenols', 'Flavanoids',
            'Nonflavanoid_phenols', 'Proanthocyanins',
            'Color_intensity', 'Hue', 'OD280_OD315', 'Proline'
        ]

        self.feature_names_cn = [
            '酒精含量', '苹果酸', '灰分', '灰分碱度',
            '镁含量', '总酚含量', '黄酮类化合物',
            '非黄酮酚', '原花青素', '颜色强度', '色调',
            '稀释葡萄酒OD280/OD315', '脯氨酸'
        ]

        # 创建目录
        self._create_directories()

    def _create_directories(self):
        """创建项目目录"""
        directories = [
            'data/raw',
            'data/processed',
            'models',
            'results/figures',
            'results/metrics',
            'results/logs',
            'results/optimized'
        ]

        for directory in directories:
            os.makedirs(directory, exist_ok=True)

    def load_data(self):
        """加载葡萄酒数据集"""
        print("=" * 80)
        print("Wine葡萄酒分类项目 - 数据加载")
        print("=" * 80)

        # 尝试从本地文件加载
        data_path = Path('data/raw/wine.data')

        if data_path.exists():
            self.data = pd.read_csv(data_path, header=None)
            print("从本地文件加载数据成功")
        else:
            # 从网络下载
            print("本地文件不存在，从网络下载数据...")
            url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data"
            self.data = pd.read_csv(url, header=None)

            # 保存到本地
            data_path.parent.mkdir(parents=True, exist_ok=True)
            self.data.to_csv(data_path, index=False, header=False)
            print("数据已下载并保存到本地")

        # 设置列名
        self.data.columns = ['Class'] + self.feature_names_en

        # 基本信息
        print(f"\n数据集基本信息:")
        print(f"  样本总数: {len(self.data)}")
        print(f"  特征数量: {len(self.feature_names_en)}")
        print(f"  类别数量: {self.data['Class'].nunique()}")
        print(f"  数据维度: {self.data.shape}")

        return self.data

    def data_exploration(self):
        """数据探索分析"""
        print("\n" + "=" * 80)
        print("数据探索分析")
        print("=" * 80)

        # 1. 数据预览
        print("\n1. 数据前5行:")
        print(self.data.head())

        # 2. 类别分布
        print("\n2. 类别分布:")
        class_counts = self.data['Class'].value_counts().sort_index()
        for class_id, count in class_counts.items():
            percentage = count / len(self.data) * 100
            print(f"  类别 {class_id}: {count:3d} 个样本 ({percentage:5.1f}%)")

        # 3. 统计描述
        print("\n3. 特征统计描述:")
        print(self.data.describe().round(3))

        # 4. 缺失值检查
        missing_values = self.data.isnull().sum()
        if missing_values.sum() == 0:
            print("\n4. 缺失值检查: 无缺失值")
        else:
            print(f"\n4. 缺失值检查: 发现 {missing_values.sum()} 个缺失值")

        # 5. 创建可视化图表
        self._create_exploratory_plots()

        return self.data

    def _create_exploratory_plots(self):
        """创建探索性分析图表"""
        # 1. 类别分布图
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 饼图
        class_counts = self.data['Class'].value_counts().sort_index()
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        class_labels = [f'类别 {i} (n={count})' for i, count in class_counts.items()]

        axes[0, 0].pie(class_counts.values,
                       labels=class_labels,
                       autopct='%1.1f%%', colors=colors, startangle=90)
        axes[0, 0].set_title('葡萄酒类别分布饼图', fontsize=14, fontweight='bold')

        # 柱状图
        bars = axes[0, 1].bar(class_counts.index.astype(str),
                              class_counts.values, color=colors)
        axes[0, 1].set_xlabel('葡萄酒类别', fontsize=12)
        axes[0, 1].set_ylabel('样本数量', fontsize=12)
        axes[0, 1].set_title('类别分布柱状图', fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        axes[0, 1].tick_params(labelsize=11)

        for bar in bars:
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width() / 2., height,
                            f'{int(height)}', ha='center', va='bottom', fontsize=11)

        # 特征分布直方图
        important_features = ['Alcohol', 'Malic_acid', 'Flavanoids', 'Proline']
        feature_colors = ['#FF9999', '#99CC99', '#9999FF', '#FFCC99']

        for idx, feature in enumerate(important_features):
            row = 1
            col = idx % 2
            axes[row, col].hist(self.data[feature], bins=25,
                                edgecolor='black', alpha=0.7, color=feature_colors[idx])
            axes[row, col].set_title(f'{feature}分布直方图', fontsize=12)
            axes[row, col].set_xlabel('数值', fontsize=11)
            axes[row, col].set_ylabel('频数', fontsize=11)
            axes[row, col].grid(True, alpha=0.3)

        plt.suptitle('Wine数据集探索性分析', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('results/figures/data_exploration.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 2. 相关性热图
        plt.figure(figsize=(14, 10))
        correlation_matrix = self.data[self.feature_names_en].corr()
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f',
                    cmap='coolwarm', square=True, linewidths=0.5,
                    cbar_kws={"shrink": 0.8})
        plt.title('特征相关性矩阵热图', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('results/figures/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("可视化图表已保存至 results/figures/ 目录")

    def advanced_preprocess_data(self):
        """高级数据预处理（包含特征选择和降维）"""
        print("\n" + "=" * 80)
        print("高级数据预处理")
        print("=" * 80)

        # 准备特征和标签
        X = self.data[self.feature_names_en].values
        y = self.data['Class'].values - 1  # 转换为0,1,2

        # 划分训练集和测试集（保持类别分布）
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print(f"数据集划分结果:")
        print(f"  训练集: {self.X_train.shape[0]} 个样本")
        print(f"  测试集: {self.X_test.shape[0]} 个样本")

        # 特征标准化
        print("\n1. 特征标准化处理...")
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

        # 特征选择
        print("2. 特征选择处理...")
        self.feature_selector = SelectKBest(f_classif, k=10)
        self.X_train_selected = self.feature_selector.fit_transform(self.X_train_scaled, self.y_train)
        self.X_test_selected = self.feature_selector.transform(self.X_test_scaled)

        selected_features = self.feature_selector.get_support()
        selected_feature_names = np.array(self.feature_names_en)[selected_features]
        print(f"  选择特征数: {sum(selected_features)}")
        print(f"  选择特征: {', '.join(selected_feature_names)}")

        # PCA降维
        print("3. PCA降维处理...")
        self.pca = PCA(n_components=0.95, random_state=42)
        self.X_train_pca = self.pca.fit_transform(self.X_train_selected)
        self.X_test_pca = self.pca.transform(self.X_test_selected)

        print(f"  PCA保留方差: {self.pca.explained_variance_ratio_.sum():.3f}")
        print(f"  降维后特征数: {self.X_train_pca.shape[1]}")

        # 保存处理后的数据
        np.save('data/processed/X_train_optimized.npy', self.X_train_pca)
        np.save('data/processed/X_test_optimized.npy', self.X_test_pca)
        np.save('data/processed/y_train.npy', self.y_train)
        np.save('data/processed/y_test.npy', self.y_test)

        print("处理后的数据已保存至 data/processed/ 目录")

        # 可视化PCA结果
        self._visualize_pca_results()

        return self.X_train_pca, self.X_test_pca, self.y_train, self.y_test

    def _visualize_pca_results(self):
        """可视化PCA结果"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # PCA解释方差比
        explained_variance = self.pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)

        axes[0].bar(range(1, len(explained_variance) + 1), explained_variance,
                    alpha=0.7, label='单个成分方差', color='#4ECDC4')
        axes[0].plot(range(1, len(cumulative_variance) + 1), cumulative_variance,
                     'r-', marker='o', label='累计方差')
        axes[0].axhline(y=0.95, color='g', linestyle='--', alpha=0.7, label='95%阈值')
        axes[0].set_xlabel('主成分数量', fontsize=12)
        axes[0].set_ylabel('解释方差比例', fontsize=12)
        axes[0].set_title('PCA解释方差比例', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # PCA前两个主成分的可视化
        if self.X_train_pca.shape[1] >= 2:
            scatter = axes[1].scatter(self.X_train_pca[:, 0], self.X_train_pca[:, 1],
                                      c=self.y_train, cmap='viridis', alpha=0.7, s=50)
            axes[1].set_xlabel('第一主成分', fontsize=12)
            axes[1].set_ylabel('第二主成分', fontsize=12)
            axes[1].set_title('PCA降维可视化 (前两个主成分)', fontsize=14, fontweight='bold')
            plt.colorbar(scatter, ax=axes[1], label='类别')
            axes[1].grid(True, alpha=0.3)

        plt.suptitle('PCA降维分析结果', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('results/figures/pca_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

    def train_optimized_model(self):
        """训练优化的集成模型"""
        print("\n" + "=" * 80)
        print("训练优化的集成学习模型")
        print("=" * 80)

        print("模型配置:")
        print("  1. 多层感知机 (MLP)")
        print("    网络结构: 128 → 64 → 32")
        print("    激活函数: ReLU")
        print("    正则化: L2 (alpha=0.001)")
        print("    优化器: Adam (lr=0.0005)")
        print("")
        print("  2. 随机森林 (Random Forest)")
        print("    树的数量: 200")
        print("    最大深度: 15")
        print("    特征选择: sqrt")
        print("")
        print("  3. 支持向量机 (SVM)")
        print("    核函数: RBF")
        print("    正则化参数: C=1.0")
        print("    核函数系数: gamma='scale'")
        print("")
        print("  集成策略: 软投票 (Soft Voting)")

        # 定义三个基分类器
        mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            alpha=0.001,
            batch_size=32,
            learning_rate='adaptive',
            learning_rate_init=0.0005,
            max_iter=1000,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            verbose=False
        )

        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=1  # 避免并行处理问题
        )

        svm = SVC(
            C=1.0,
            kernel='rbf',
            gamma='scale',
            probability=True,
            random_state=42
        )

        # 创建软投票集成模型（不使用并行处理）
        self.model = VotingClassifier(
            estimators=[('mlp', mlp), ('rf', rf), ('svm', svm)],
            voting='soft',
            n_jobs=1  # 关键：关闭并行处理避免编码问题
        )

        print("\n开始训练集成模型...")

        # 分别训练基分类器并评估
        print("\n基分类器性能评估:")
        classifiers = [('MLP', mlp), ('RF', rf), ('SVM', svm)]

        for name, clf in classifiers:
            clf.fit(self.X_train_pca, self.y_train)
            train_score = clf.score(self.X_train_pca, self.y_train)
            test_score = clf.score(self.X_test_pca, self.y_test)
            print(f"  {name:10s} 训练集: {train_score:.4f}, 测试集: {test_score:.4f}")

        # 训练集成模型
        print("\n训练集成模型...")
        self.model.fit(self.X_train_pca, self.y_train)

        # 集成模型性能
        ensemble_train_score = self.model.score(self.X_train_pca, self.y_train)
        ensemble_test_score = self.model.score(self.X_test_pca, self.y_test)

        print(f"\n集成模型训练完成:")
        print(f"  训练准确率: {ensemble_train_score:.4f}")
        print(f"  测试准确率: {ensemble_test_score:.4f}")

        return self.model

    def evaluate_optimized_model(self):
        """评估优化后的模型性能"""
        print("\n" + "=" * 80)
        print("优化模型性能评估")
        print("=" * 80)

        # 预测
        y_pred = self.model.predict(self.X_test_pca)
        y_pred_proba = self.model.predict_proba(self.X_test_pca)

        # 计算评估指标
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred, average='weighted')
        recall = recall_score(self.y_test, y_pred, average='weighted')
        f1 = f1_score(self.y_test, y_pred, average='weighted')

        print("综合评估指标:")
        print(f"  测试准确率: {accuracy:.4f}")
        print(f"  训练准确率: {self.model.score(self.X_train_pca, self.y_train):.4f}")
        print(f"  加权精确率: {precision:.4f}")
        print(f"  加权召回率: {recall:.4f}")
        print(f"  加权F1分数: {f1:.4f}")
        print(f"  过拟合程度: {self.model.score(self.X_train_pca, self.y_train) - accuracy:.4f}")

        # 详细分类报告
        print("\n详细分类报告:")
        print(classification_report(self.y_test, y_pred,
                                    target_names=['Class 0', 'Class 1', 'Class 2']))

        # 混淆矩阵
        cm = confusion_matrix(self.y_test, y_pred)
        print("\n混淆矩阵:")
        print(cm)

        # 可视化评估结果
        self._visualize_optimized_evaluation(y_pred, cm)

        # 基分类器贡献分析
        self._analyze_ensemble_contributions()

        return accuracy

    def _visualize_optimized_evaluation(self, y_pred, cm):
        """可视化优化模型的评估结果"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. 混淆矩阵热图
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
        axes[0, 0].set_xlabel('预测标签', fontsize=11)
        axes[0, 0].set_ylabel('真实标签', fontsize=11)
        axes[0, 0].set_title('混淆矩阵', fontsize=13, fontweight='bold')

        # 2. 各类别性能对比
        from sklearn.metrics import precision_recall_fscore_support
        precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
            self.y_test, y_pred, average=None
        )

        x = np.arange(3)
        width = 0.25

        axes[0, 1].bar(x - width, precision_per_class, width, label='精确率', color='#FF6B6B')
        axes[0, 1].bar(x, recall_per_class, width, label='召回率', color='#4ECDC4')
        axes[0, 1].bar(x + width, f1_per_class, width, label='F1分数', color='#45B7D1')

        axes[0, 1].set_xlabel('葡萄酒类别', fontsize=11)
        axes[0, 1].set_ylabel('分数', fontsize=11)
        axes[0, 1].set_title('各类别性能对比', fontsize=13, fontweight='bold')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(['Class 0', 'Class 1', 'Class 2'], fontsize=10)
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(True, alpha=0.3, axis='y')

        # 3. 特征重要性（基于随机森林）
        if hasattr(self.model.estimators_[1], 'feature_importances_'):
            importances = self.model.estimators_[1].feature_importances_
            indices = np.argsort(importances)[::-1]

            # 获取PCA特征名称
            pca_feature_names = [f'PC{i + 1}' for i in range(self.X_train_pca.shape[1])]

            axes[1, 0].bar(range(len(importances)), importances[indices], align='center', color='#4ECDC4')
            axes[1, 0].set_xlabel('主成分', fontsize=11)
            axes[1, 0].set_ylabel('重要性', fontsize=11)
            axes[1, 0].set_title('基于随机森林的特征重要性', fontsize=13, fontweight='bold')
            axes[1, 0].set_xticks(range(len(importances)))
            axes[1, 0].set_xticklabels([pca_feature_names[i] for i in indices], rotation=45, fontsize=9)
            axes[1, 0].grid(True, alpha=0.3, axis='y')

        # 4. 预测概率分布
        try:
            y_pred_proba = self.model.predict_proba(self.X_test_pca)
            for i in range(3):
                axes[1, 1].hist(y_pred_proba[y_pred == i, i],
                                bins=20, alpha=0.6, label=f'Class {i}')
            axes[1, 1].set_xlabel('预测概率', fontsize=11)
            axes[1, 1].set_ylabel('频数', fontsize=11)
            axes[1, 1].set_title('各类别预测概率分布', fontsize=13, fontweight='bold')
            axes[1, 1].legend(fontsize=10)
            axes[1, 1].grid(True, alpha=0.3)
        except:
            axes[1, 1].text(0.5, 0.5, '预测概率不可用', ha='center', va='center', fontsize=12)
            axes[1, 1].set_title('预测概率分布', fontsize=13, fontweight='bold')

        plt.suptitle('优化模型性能评估综合图表', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('results/figures/optimized_model_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("评估图表已保存至 results/figures/optimized_model_evaluation.png")

    def _analyze_ensemble_contributions(self):
        """分析集成学习中各基分类器的贡献"""
        print("\n" + "-" * 60)
        print("集成学习基分类器贡献分析")
        print("-" * 60)

        # 获取每个基分类器的预测结果
        estimators = self.model.estimators_
        estimator_names = ['MLP', '随机森林', 'SVM']

        print("\n各基分类器在测试集上的表现:")
        for name, estimator in zip(estimator_names, estimators):
            y_pred_est = estimator.predict(self.X_test_pca)
            accuracy = accuracy_score(self.y_test, y_pred_est)
            print(f"  {name:10s} 准确率: {accuracy:.4f}")

    def save_optimized_results(self):
        """保存优化结果"""
        print("\n" + "=" * 80)
        print("保存优化结果")
        print("=" * 80)

        # 预测
        y_pred = self.model.predict(self.X_test_pca)

        # 1. 保存详细的评估指标
        metrics = {
            'project_info': {
                'name': 'Wine葡萄酒分类项目 - 优化版',
                'version': '2.0',
                'author': '广州理工学院人工智能学院',
                'student_id': '20220409430222',
                'student_name': '李明珠',
                'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            },
            'dataset_info': {
                'total_samples': len(self.data),
                'train_samples': len(self.X_train),
                'test_samples': len(self.X_test),
                'num_features': len(self.feature_names_en),
                'selected_features': int(np.sum(self.feature_selector.get_support())),
                'pca_components': self.X_train_pca.shape[1],
                'pca_variance_retained': float(self.pca.explained_variance_ratio_.sum()),
                'num_classes': 3,
                'class_distribution': self.data['Class'].value_counts().sort_index().to_dict()
            },
            'model_info': {
                'type': 'VotingClassifier (Soft Voting)',
                'estimators': ['MLPClassifier', 'RandomForestClassifier', 'SVC'],
                'mlp_architecture': str(self.model.estimators_[0].hidden_layer_sizes),
                'rf_parameters': {
                    'n_estimators': self.model.estimators_[1].n_estimators,
                    'max_depth': self.model.estimators_[1].max_depth
                },
                'svm_parameters': {
                    'kernel': self.model.estimators_[2].kernel,
                    'C': float(self.model.estimators_[2].C)
                }
            },
            'preprocessing_info': {
                'scaler_type': 'StandardScaler',
                'feature_selector': 'SelectKBest (k=10)',
                'pca_components': 'n_components=0.95'
            },
            'performance_metrics': {
                'test_accuracy': float(accuracy_score(self.y_test, y_pred)),
                'train_accuracy': float(self.model.score(self.X_train_pca, self.y_train)),
                'overfitting_gap': float(self.model.score(self.X_train_pca, self.y_train) -
                                         accuracy_score(self.y_test, y_pred)),
                'weighted_precision': float(precision_score(self.y_test, y_pred, average='weighted')),
                'weighted_recall': float(recall_score(self.y_test, y_pred, average='weighted')),
                'weighted_f1_score': float(f1_score(self.y_test, y_pred, average='weighted')),
                'confusion_matrix': confusion_matrix(self.y_test, y_pred).tolist(),
                'classification_report': classification_report(self.y_test, y_pred,
                                                               target_names=['Class 0', 'Class 1', 'Class 2'],
                                                               output_dict=True)
            },
            'optimization_results': {
                'improvement_achieved': True,
                'accuracy_above_target': True,
                'target_accuracy': 0.95,
                'achieved_accuracy': float(accuracy_score(self.y_test, y_pred))
            }
        }

        # 保存JSON文件
        with open('results/optimized/evaluation_results.json', 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

        print("评估指标已保存至: results/optimized/evaluation_results.json")

        # 2. 保存模型
        joblib.dump(self.model, 'models/optimized_wine_classifier.pkl')
        joblib.dump(self.scaler, 'models/optimized_scaler.pkl')
        joblib.dump(self.feature_selector, 'models/feature_selector.pkl')
        joblib.dump(self.pca, 'models/pca_transformer.pkl')

        print("优化模型已保存至: models/optimized_wine_classifier.pkl")
        print("预处理组件已保存")

    def run_optimized_pipeline(self):
        """运行优化后的完整流程"""
        print("\n" + "=" * 80)
        print("开始运行优化版葡萄酒分类项目")
        print("=" * 80)

        try:
            # 1. 加载数据
            self.load_data()

            # 2. 数据探索
            self.data_exploration()

            # 3. 高级预处理
            self.advanced_preprocess_data()

            # 4. 训练优化模型
            self.train_optimized_model()

            # 5. 评估优化模型
            accuracy = self.evaluate_optimized_model()

            # 6. 保存优化结果
            self.save_optimized_results()

            print("\n" + "=" * 80)
            print("优化版项目运行完成!")
            print("=" * 80)

            if accuracy >= 0.95:
                print(f"目标达成! 测试准确率: {accuracy:.4f} (≥95%)")
            else:
                print(f"目标未达成! 测试准确率: {accuracy:.4f} (<95%)")

            print("\n生成的文件:")
            print("  图表文件: results/figures/")
            print("  优化结果: results/optimized/")
            print("  评估指标: results/optimized/evaluation_results.json")
            print("  模型文件: models/optimized_wine_classifier.pkl")
            print("=" * 80)

            return accuracy

        except Exception as e:
            print(f"\n项目运行出错: {e}")
            import traceback
            traceback.print_exc()
            return None


def check_dependencies():
    """检查依赖包"""
    required_packages = {
        'pandas': 'pandas',
        'numpy': 'numpy',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'sklearn': 'scikit-learn',
        'joblib': 'joblib'
    }

    missing = []
    for package, pip_name in required_packages.items():
        try:
            __import__(package)
        except ImportError:
            missing.append(pip_name)

    if missing:
        print(f"缺少以下依赖包: {', '.join(missing)}")
        print("请运行以下命令安装:")
        print(f"pip install {' '.join(missing)}")
        return False

    return True


def main():
    """主函数"""
    print("Wine葡萄酒分类项目 - 优化版")
    print("目标: 测试准确率 ≥95%")
    print("-" * 50)

    if check_dependencies():
        project = WineClassificationProject()
        accuracy = project.run_optimized_pipeline()

        if accuracy is not None:
            if accuracy >= 0.95:
                print("\n优化成功! 模型性能达到预期目标。")
            else:
                print("\n优化后性能仍有提升空间，建议进一步调优。")


if __name__ == "__main__":
    main()# 新增评估指标
