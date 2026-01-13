"""
OOD检测实验主脚本
目标：在10-Fold交叉验证下，评估CDM融合模型的OOD检测性能
数据：ID (CSM/PS, 500样本) vs OOD (HOA, 1820样本)
输出：AUROC和AUPR的均值±标准差
"""

import sys
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import random
import time
import warnings
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 导入ResNet模型
from net_last_muti import ResNet

warnings.filterwarnings('ignore')

# ==================== 全局随机种子设定 ==================== #
def setup_seed(seed):
    """
    设置所有随机源的种子，确保实验可复现性
    """
    # 固定numpy
    np.random.seed(seed)
    # 固定random
    random.seed(seed)
    # 固定PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 确保CUDNN的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================== 工具函数 ==================== #

def cal_acc(confusion_matrix):
    """
    计算平均类别准确率（复用原有逻辑）
    """
    FP = confusion_matrix.sum(axis=0) - np.diag(confusion_matrix)
    FN = confusion_matrix.sum(axis=1) - np.diag(confusion_matrix)
    TP = np.diag(confusion_matrix)
    TN = confusion_matrix.sum() - (FP + FN + TP)
    FP = FP.astype(float)
    FN = FN.astype(float)
    TP = TP.astype(float)
    TN = TN.astype(float)
    ACC = (TP + TN) / (TP + FP + FN + TN)
    mean_acc = np.round(np.mean(ACC), 4)
    return mean_acc


def get_y_label():
    """
    读取ID数据的标签和分组信息
    """
    multi_class = pd.read_excel(r'/root/data1/xiugao/label.xlsx',
                                sheet_name='Sheet1', header=0, skiprows=0)
    label = np.array(multi_class.iloc[:, 0])
    group = np.array(multi_class.iloc[:, 1])
    id_num = np.array(multi_class.iloc[:, 2])
    label_num = np.array(multi_class.iloc[:, 3])
    return label, group, id_num, label_num


# ==================== CDM融合相关函数 ==================== #

def softmax_to_dirichlet(probs):
    """
    将概率转换为狄利克雷分布的alpha参数
    """
    import torch.distributions as distributions
    adjusted_probs = probs
    alpha = adjusted_probs + 1
    dirichlet = distributions.Dirichlet(alpha)
    return dirichlet


def Uncertainty_aware_Fusion_adaptive(alpha, classes, accuracies):
    """
    自适应加权融合（复用CDM_10folds.py的逻辑）
    """
    def Sub_UF(alpha1, alpha2, weight1, weight2):
        alpha = dict()
        alpha[0], alpha[1] = alpha1, alpha2
        b, S, E, u = dict(), dict(), dict(), dict()
        
        for v in range(2):
            S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
            E[v] = alpha[v] - 1
            b[v] = E[v] / (S[v].expand(E[v].shape))
            u[v] = classes / S[v]
        
        bu0 = torch.mul(b[0], 1 - u[0])
        bu1 = torch.mul(b[1], 1 - u[1])
        
        b_f = weight1 * b[0] + weight2 * b[1] + bu0 * bu1
        u_f = u[0] * u[1]
        
        S_f = classes / u_f
        e_f = torch.mul(b_f, S_f.expand(b_f.shape))
        alpha_f = e_f
        
        return alpha_f, u_f
    
    weight1 = accuracies[0]
    weight2 = accuracies[1]
    
    alpha_fuse, u_fuse = Sub_UF(alpha[0], alpha[1], weight1, weight2)
    return alpha_fuse, u_fuse


# ==================== 预处理步骤0：一次性特征选择 ==================== #

def preprocessing_feature_selection(random_seed=42):
    """
    预处理步骤0：一次性全局特征选择
    返回：最优特征数量N和特征名称列表
    """
    print("\n" + "="*80)
    print("预处理步骤0：一次性全局特征选择")
    print("="*80)
    
    # 读取全部500个ID样本的特征数据
    X = pd.read_excel(r'/root/data1/xiugao/feature_18ch.xlsx', header=0)
    print(f"读取特征数据：{X.shape}")
    
    # 读取标签和分组信息
    label, group, id_num, label_num = get_y_label()
    y = label
    
    # ========== 阶段一：SHAP分析 ========== #
    print("\n阶段一：SHAP特征重要性分析...")
    
    scaler = MinMaxScaler()
    skf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=random_seed)
    
    # 训练MLP并计算SHAP值
    best_score = 0
    shap_values_list = []
    
    for train_index, test_index in skf.split(X, y, group):
        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]
        y_train = y[train_index]
        y_test = y[test_index]
        
        scaler.fit(X_train)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 训练MLP
        model = MLPClassifier(hidden_layer_sizes=(128,), activation='relu',
                             solver='adam', max_iter=500, random_state=random_seed)
        model.fit(X_train_scaled, y_train)
        
        # 计算SHAP值
        explainer = shap.KernelExplainer(model.predict_proba, X_train_scaled[:100])
        shap_values = explainer.shap_values(X_test_scaled)
        shap_values_list.append(shap_values)
    
    # 聚合SHAP值
    shap_values_aggregated = np.concatenate([sv[1] for sv in shap_values_list], axis=0)
    feat_importance = np.mean(np.abs(shap_values_aggregated), axis=0)
    
    # 按重要性排序
    order = np.argsort(feat_importance)[::-1]
    feature_names = X.columns.tolist()
    feature_names_sorted = [feature_names[i] for i in order]
    
    print(f"SHAP分析完成，特征按重要性排序")
    
    # ========== 阶段二：特征数量筛选 ========== #
    print("\n阶段二：特征数量筛选（从360到1）...")
    print("注意：这个过程可能需要较长时间（1-2小时）...")
    
    X_sorted = X.iloc[:, order]
    
    best_N = 360
    best_score = 0
    best_hidden = 64
    best_iter = 500
    
    # 【修正】完整复用new_two_mlp_1080.py的逻辑
    # 从360个特征开始逐步减少（每次减1）
    for ii in range(360, 0, -1):
        X_subset = X_sorted.iloc[:, :ii]
        
        # 遍历不同的超参数组合
        for hidden_layer_sizes in [50, 60, 70, 80, 90]:
            for max_iter in [500]:
                
                # 10折交叉验证
                MATRIX = 0
                SKF = 0
                
                for train_index, test_index in skf.split(X_subset, y, group):
                    X_train = X_subset.iloc[train_index]
                    X_test = X_subset.iloc[test_index]
                    y_train = y[train_index]
                    y_test = y[test_index]
                    
                    scaler_temp = MinMaxScaler()
                    scaler_temp.fit(X_train)
                    X_train_scaled = scaler_temp.transform(X_train)
                    X_test_scaled = scaler_temp.transform(X_test)
                    
                    model_temp = MLPClassifier(
                        hidden_layer_sizes=(hidden_layer_sizes,),
                        activation='relu',
                        solver='adam',
                        max_iter=max_iter,
                        random_state=random_seed
                    )
                    model_temp.fit(X_train_scaled, y_train)
                    
                    y_pred = model_temp.predict(X_test_scaled)
                    cnf_matrix = confusion_matrix(y_test, y_pred, labels=[1, 2])
                    MATRIX = MATRIX + cnf_matrix
                    SKF += 1
                
                # 计算当前超参数组合的平均准确率
                score = cal_acc(MATRIX)
                
                # 更新最佳超参数
                if score >= best_score:
                    best_score = score
                    best_N = ii
                    best_hidden = hidden_layer_sizes
                    best_iter = max_iter
        
        # 每10个特征打印一次进度
        if ii % 10 == 0:
            print(f"  特征数量={ii}, 当前最佳N={best_N}, 最佳准确率={best_score:.4f}")
    
    print(f"\n最优特征数量：N = {best_N}, 准确率 = {best_score:.4f}")
    print(f"最优超参数：hidden_layer_sizes = {best_hidden}, max_iter = {best_iter}")
    
    # 保存最优特征到Excel
    optimal_features = feature_names_sorted[:best_N]
    optimal_importance = feat_importance[order[:best_N]]
    
    df_optimal = pd.DataFrame({
        'Feature_Name': optimal_features,
        'SHAP_Importance': optimal_importance
    })
    
    save_path = r'/root/data1/xiugao/optimal_features_18ch.xlsx'
    df_optimal.to_excel(save_path, index=False)
    print(f"最优特征已保存到：{save_path}")
    
    return best_N, optimal_features


# ==================== ResNet数据集类 ==================== #

class ResNetDataset(Dataset):
    """ResNet使用的数据集类（原始时间序列）"""
    def __init__(self, label_nums, labels, data_mean, data_std):
        self.label_nums = label_nums
        self.labels = labels
        self.data_mean = data_mean
        self.data_std = data_std
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, index):
        label_num = self.label_nums[index]
        # label_num就是文件编号（如果label.xlsx的num列本身是165-664）
        # 如果label.xlsx的num列是0-499，则需要+165
        
        # 读取数据
        data_read = np.loadtxt(
            r'/root/data1/xiugao/dataset_timeseries3/ImageData%d.txt' % label_num,
            delimiter=','
        )
        data_read = data_read.reshape([54, 601])
        
        # 提取前18个通道
        data_read = data_read[0:18, :]
        
        # 降采样到101个时间点
        indices = np.linspace(0, 600, 101).astype(int)
        data_read = data_read[:, indices]
        
        # 归一化
        data_read = (data_read.reshape(1, 18, 101) - self.data_mean) / self.data_std
        
        # Reshape为 (6, 3, 101)
        data_read = data_read.reshape(18, 101).reshape([6, 3, 101])
        
        data = torch.Tensor(data_read)
        label = torch.tensor(self.labels[index] - 1, dtype=torch.int64)
        
        return data, label


# ==================== 证据损失函数 ==================== #

class evidential_loss(nn.Module):
    def __init__(self, num_classes, annealing_step):
        super(evidential_loss, self).__init__()
        self.num_classes = num_classes
        self.annealing_step = annealing_step
        self.softplus = nn.Softplus()
    
    def kl_divergence(self, alpha, num_classes):
        ones = torch.ones([1, num_classes], dtype=torch.float32, device=alpha.device)
        sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
        first_term = (
            torch.lgamma(sum_alpha)
            - torch.lgamma(alpha).sum(dim=1, keepdim=True)
            + torch.lgamma(ones).sum(dim=1, keepdim=True)
            - torch.lgamma(ones.sum(dim=1, keepdim=True))
        )
        second_term = (
            (alpha - ones)
            .mul(torch.digamma(alpha) - torch.digamma(sum_alpha))
            .sum(dim=1, keepdim=True)
        )
        kl = first_term + second_term
        return kl
    
    def edl_loss(self, func, y, alpha, epoch_num):
        S = torch.sum(alpha, dim=1, keepdim=True)
        A = torch.sum(y * (func(S) - func(alpha)), dim=1, keepdim=True)
        annealing_coef = torch.min(
            torch.tensor(1.0, dtype=torch.float32),
            torch.tensor(epoch_num / self.annealing_step, dtype=torch.float32),
        )
        kl_alpha = (alpha - 1) * (1 - y) + 1
        kl_div = annealing_coef * self.kl_divergence(kl_alpha, self.num_classes)
        return A + kl_div
    
    def edl_digamma_loss(self, alpha, target, epoch_num):
        loss = self.edl_loss(torch.digamma, target, alpha, epoch_num)
        return torch.mean(loss)
    
    def get_loss(self, evidences, target, epoch_num):
        loss_acc = 0.0
        for v in range(len(evidences)):
            alpha = evidences[v] + 1
            loss_acc += self.edl_digamma_loss(alpha, target, epoch_num)
        loss_acc = loss_acc / len(evidences)
        return loss_acc
    
    def get_evidence_loss(self, pred, target, epoch_num):
        evidence = self.softplus(pred)
        target = target.to(torch.int64)
        target = torch.nn.functional.one_hot(target, self.num_classes)
        loss_evi = self.get_loss([evidence], target, epoch_num=epoch_num)
        return loss_evi


# ==================== 主函数 ==================== #

def main():
    # 全局随机种子
    random_seed = 42
    setup_seed(random_seed)
    print(f"全局随机种子设置为：{random_seed}")
    
    start_time = time.time()
    print(f"实验开始时间：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
    
    # ========== 预处理步骤0：一次性特征选择 ========== #
    N_optimal, optimal_features = preprocessing_feature_selection(random_seed)
    
    # ========== 加载数据 ========== #
    print("\n" + "="*80)
    print("加载数据")
    print("="*80)
    
    # ID数据
    label, group, id_num, label_num = get_y_label()
    print(f"ID数据（CSM/PS）：{len(label)}个样本")
    
    # ID特征数据
    X_id_full = pd.read_excel(r'/root/data1/xiugao/feature_18ch.xlsx', header=0)
    X_id_optimal = X_id_full[optimal_features]
    print(f"ID特征数据：{X_id_optimal.shape}（使用{N_optimal}个最优特征）")
    
    # OOD特征数据
    X_ood_full = pd.read_excel(r'/root/data1/xiugao/ood_features.xlsx', header=0)
    X_ood_optimal = X_ood_full[optimal_features]
    print(f"OOD数据（HOA）：{X_ood_optimal.shape}")
    
    # ========== K-Fold交叉验证循环 ========== #
    n_splits = 10
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    
    AUROC_list = []
    AUPR_list = []
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"\n使用设备：{device}")
    
    fold = 1
    for train_index, val_index in skf.split(label, label, group):
        print("\n" + "="*80)
        print(f"Fold {fold}/10")
        print("="*80)
        
        # ========== 步骤(1) 数据划分 ========== #
        print(f"\n步骤(1) 数据划分")
        
        # ID训练集和验证集
        label_num_train = label_num[train_index]
        label_num_val = label_num[val_index]
        label_train = label[train_index]
        label_val = label[val_index]
        group_train = group[train_index]
        
        print(f"  ID_train: {len(label_train)}个样本")
        print(f"  ID_val: {len(label_val)}个样本")
        print(f"  OOD_test: {len(X_ood_optimal)}个样本")
        
        # ========== 步骤(2) 模型重训 ========== #
        print(f"\n步骤(2) 模型重训")
        
        # ===== 训练ResNet ===== #
        print("  训练ResNet模型...")
        
        # 计算归一化参数
        data_read_1 = np.zeros([1, 18, 101])
        for i in range(len(label_num_train)):
            label_num1 = label_num_train[i]
            # label_num1就是文件编号（如果label.xlsx的num列本身是165-664）
            data_read1 = np.loadtxt(
                r'/root/data1/xiugao/dataset_timeseries3/ImageData%d.txt' % label_num1,
                delimiter=','
            )
            data_read = data_read1.reshape([1, 54, 601])
            data_read_extracted = data_read[:, 0:18, :]
            indices = np.linspace(0, 600, 101).astype(int)
            data_read_downsampled = data_read_extracted[:, :, indices]
            data_read_1 = np.vstack([data_read_1, data_read_downsampled])
        
        data_read_1 = data_read_1[1:, :, :]
        data_read_1_mean = np.mean(data_read_1, axis=(0, 2), keepdims=True)
        data_read_1_std = np.std(data_read_1, axis=(0, 2), keepdims=True)
        
        # 创建数据集
        train_dataset = ResNetDataset(label_num_train, label_train, 
                                      data_read_1_mean, data_read_1_std)
        val_dataset = ResNetDataset(label_num_val, label_val,
                                    data_read_1_mean, data_read_1_std)
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=len(label_val), shuffle=False, num_workers=0)
        
        # 初始化模型
        resnet_model = ResNet(num_classes=2).to(device)
        criterion_resnet = evidential_loss(num_classes=2, annealing_step=70).to(device)
        optimizer_resnet = optim.Adam(resnet_model.parameters(), lr=1e-3)
        
        # 训练100个epoch
        num_epochs = 100
        for epoch in range(num_epochs):
            resnet_model.train()
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer_resnet.zero_grad()
                outputs, _ = resnet_model(inputs)
                loss = criterion_resnet.get_evidence_loss(outputs.cpu(), labels.cpu(), epoch)
                loss.backward()
                optimizer_resnet.step()
            
            if (epoch + 1) % 20 == 0:
                print(f"    Epoch {epoch+1}/{num_epochs} 完成")
        
        print("  ResNet训练完成")
        
        # ===== 训练MLP ===== #
        print("  训练MLP模型...")
        
        X_train_mlp = X_id_optimal.iloc[train_index].values
        X_val_mlp = X_id_optimal.iloc[val_index].values
        y_train_mlp = label_train
        y_val_mlp = label_val
        
        scaler_mlp = MinMaxScaler()
        scaler_mlp.fit(X_train_mlp)
        X_train_mlp_scaled = scaler_mlp.transform(X_train_mlp)
        X_val_mlp_scaled = scaler_mlp.transform(X_val_mlp)
        
        mlp_model = MLPClassifier(
            hidden_layer_sizes=(128,),
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=random_seed
        )
        mlp_model.fit(X_train_mlp_scaled, y_train_mlp)
        
        print("  MLP训练完成")
        
        # ========== 步骤(3) 动态生成CDM权重 ========== #
        print(f"\n步骤(3) 动态生成CDM权重")
        
        # ResNet权重
        resnet_model.eval()
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                _, outputs1 = resnet_model(inputs)
                _, predicted = torch.max(outputs1, 1)
                
                cnf_matrix_resnet = confusion_matrix(
                    labels.cpu().numpy(), 
                    predicted.cpu().numpy(), 
                    labels=[0, 1]
                )
                weight_dl_k = cal_acc(cnf_matrix_resnet)
        
        print(f"  ResNet权重（验证集准确率）：{weight_dl_k:.4f}")
        
        # MLP权重
        y_pred_mlp = mlp_model.predict(X_val_mlp_scaled)
        cnf_matrix_mlp = confusion_matrix(y_val_mlp, y_pred_mlp, labels=[1, 2])
        weight_ml_k = cal_acc(cnf_matrix_mlp)
        
        print(f"  MLP权重（验证集准确率）：{weight_ml_k:.4f}")
        
        # ========== 步骤(4) 准备OOD评估池 ========== #
        print(f"\n步骤(4) 准备OOD评估池")
        
        # ID_val + OOD_test
        n_id_val = len(label_val)
        n_ood = len(X_ood_optimal)
        n_total = n_id_val + n_ood
        
        # OOD真值标签（0=ID, 1=OOD）
        ood_labels_true = np.array([0] * n_id_val + [1] * n_ood)
        
        print(f"  评估池总样本数：{n_total}")
        print(f"  其中ID样本：{n_id_val}，OOD样本：{n_ood}")
        
        # ========== 步骤(5) 动态生成CDM输入 ========== #
        print(f"\n步骤(5) 动态生成CDM输入")
        
        # ===== ResNet推理 ===== #
        print("  ResNet推理...")
        
        resnet_probs_list = []
        
        # ID_val的ResNet推理
        resnet_model.eval()
        with torch.no_grad():
            for inputs, _ in val_loader:
                inputs = inputs.to(device)
                _, outputs1 = resnet_model(inputs)
                resnet_probs_list.append(outputs1.cpu().numpy())
        
        # OOD的ResNet推理
        # 读取OOD原始时间序列并推理
        for ood_idx in range(n_ood):
            data_read = np.loadtxt(
                r'/root/data1/xiugao/ood_data/ImageData%d.txt' % ood_idx,
                delimiter=','
            )
            # 注意：OOD数据是1818个数字（18*101），需要reshape为(18, 101)
            # np.loadtxt已经返回numpy数组，直接取前1818个元素并reshape
            data_read = data_read.flatten()[:1818].reshape(18, 101)
            
            # 归一化
            data_read = (data_read.reshape(1, 18, 101) - data_read_1_mean) / data_read_1_std
            data_read = data_read.reshape(18, 101).reshape([1, 6, 3, 101])
            
            data_tensor = torch.Tensor(data_read).to(device)
            
            with torch.no_grad():
                _, outputs1 = resnet_model(data_tensor)
                resnet_probs_list.append(outputs1.cpu().numpy())
            
            if (ood_idx + 1) % 500 == 0:
                print(f"    已处理{ood_idx + 1}/{n_ood}个OOD样本")
        
        resnet_probs_total = np.vstack(resnet_probs_list)
        print(f"  ResNet推理完成，输出形状：{resnet_probs_total.shape}")
        
        # ===== MLP推理 ===== #
        print("  MLP推理...")
        
        # ID_val + OOD的特征
        X_total_mlp = np.vstack([X_val_mlp, X_ood_optimal.values])
        X_total_mlp_scaled = scaler_mlp.transform(X_total_mlp)
        
        mlp_probs_total = mlp_model.predict_proba(X_total_mlp_scaled)
        print(f"  MLP推理完成，输出形状：{mlp_probs_total.shape}")
        
        # ========== 步骤(6-7) CDM融合和OOD分数 ========== #
        print(f"\n步骤(6-7) CDM融合和OOD分数计算")
        
        # 转换为torch tensor
        p1 = torch.tensor(mlp_probs_total, dtype=torch.float32)
        p2 = torch.tensor(resnet_probs_total, dtype=torch.float32)
        
        # 转换为alpha
        alpha1 = softmax_to_dirichlet(p1).concentration
        alpha2 = softmax_to_dirichlet(p2).concentration
        
        # CDM融合
        accuracies = [weight_ml_k, weight_dl_k]
        alpha_fuse, u_fuse = Uncertainty_aware_Fusion_adaptive(
            [alpha1, alpha2], 
            classes=2, 
            accuracies=accuracies
        )
        
        # 计算融合后的概率分布
        p_fuse = alpha_fuse / alpha_fuse.sum(dim=1, keepdim=True)
        
        # 【修正】不确定性分数U使用融合后概率的熵来计算
        # U越大，表示模型越不确定（更可能是OOD样本）
        final_U_scores = -torch.sum(p_fuse * torch.log(p_fuse + 1e-10), dim=1)
        final_U_scores = final_U_scores.cpu().numpy()
        
        print(f"  融合完成，不确定性分数形状：{final_U_scores.shape}")
        print(f"  不确定性分数范围：[{final_U_scores.min():.4f}, {final_U_scores.max():.4f}]")
        
        # ========== 步骤(8) 计算OOD指标 ========== #
        print(f"\n步骤(8) 计算OOD指标")
        
        # AUROC
        auroc_k = roc_auc_score(ood_labels_true, final_U_scores)
        AUROC_list.append(auroc_k)
        
        # AUPR
        aupr_k = average_precision_score(ood_labels_true, final_U_scores)
        AUPR_list.append(aupr_k)
        
        print(f"  Fold {fold} - AUROC: {auroc_k:.4f}, AUPR: {aupr_k:.4f}")
        
        fold += 1
    
    # ========== 步骤(9) 最终报告 ========== #
    print("\n" + "="*80)
    print("最终报告")
    print("="*80)
    
    AUROC_mean = np.mean(AUROC_list)
    AUROC_std = np.std(AUROC_list)
    AUPR_mean = np.mean(AUPR_list)
    AUPR_std = np.std(AUPR_list)
    
    print(f"\n10-Fold交叉验证结果：")
    print(f"  AUROC：{AUROC_mean:.4f} ± {AUROC_std:.4f}")
    print(f"  AUPR：{AUPR_mean:.4f} ± {AUPR_std:.4f}")
    
    print(f"\n各折详细结果：")
    for i in range(10):
        print(f"  Fold {i+1}: AUROC={AUROC_list[i]:.4f}, AUPR={AUPR_list[i]:.4f}")
    
    # 保存结果
    results = pd.DataFrame({
        'Fold': list(range(1, 11)),
        'AUROC': AUROC_list,
        'AUPR': AUPR_list
    })
    results_path = r'/root/data1/xiugao/ood_experiment_results.xlsx'
    results.to_excel(results_path, index=False)
    print(f"\n结果已保存到：{results_path}")
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"\n实验总耗时：{elapsed_time/3600:.2f}小时")
    print(f"实验结束时间：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")


if __name__ == '__main__':
    main()

