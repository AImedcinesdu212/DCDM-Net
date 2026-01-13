import sys
import copy
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import random
from scipy.ndimage import gaussian_filter1d
from torch.utils.data import DataLoader, Dataset
import time
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, roc_curve, auc as sklearn_auc
import matplotlib
# Use non-interactive backend when no GUI display is available (e.g., headless GPU servers)
if os.environ.get('DISPLAY', '') == '':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from net_last_muti import ResNet
import math
from openpyxl import load_workbook, Workbook

DATA_ROOT = os.environ.get("DCDM_DATA_ROOT", "/root/data1/xiugao")
DATASET_DIR = os.path.join(DATA_ROOT, "dataset_timeseries3")
EL_RESULT_SHEETS_DIR = os.environ.get("DCDM_EL_RESULT_DIR", os.path.join(DATA_ROOT, "EL_result_sheets"))
EL_MODEL_SAVE_DIR = os.environ.get("DCDM_MODEL_DIR", os.path.join(DATA_ROOT, "EL_model_save"))
LABEL_FILE = os.path.join(DATA_ROOT, "label.xlsx")
TRUE_LABEL_SKF_FILE = os.path.join(DATA_ROOT, "ture_label_skf.xlsx")
TRUE_LABEL_FILE = os.path.join(DATA_ROOT, "ture_label.xlsx")

# 获取分类标签、分组信息、ID、标签编号/顺序(用于构建文件路径)
def get_y_label():
    multi_class = pd.read_excel(LABEL_FILE,
                                sheet_name='Sheet1', header=0, skiprows=0)
    # 返回的是一个一维数组
    label = np.array(multi_class.iloc[:, 0])
    group = np.array(multi_class.iloc[:, 1])
    id1 = np.array(multi_class.iloc[:, 2])
    # 返回的是一个一维数组
    label_num = np.array(multi_class.iloc[:, 3])
    return label, group, id1, label_num

class subDataset_train(Dataset):
    # 初始化，定义数据内容和标签
    def __init__(self, label, label_num):
        self.label = label
        # label_num本身就是数组，赋值给self.label_num后依然为数组。
        self.label_num = label_num

    # 返回数据集大小(有多少个样本)
    def __len__(self):
        return len(self.label)
    # 得到数据内容和标签
    def __getitem__(self, index):
        # self.label_num 在 subDataset_train 的 __init__ 方法中被赋值为上面 get_y_label() 返回的那个一维NumPy数组。
        # self.label_num[index]的操作是从这个一维NumPy数组中取出第index个元素
        # 如果 self.label_num 是 np.array([0, 1, 2, 3, 4])，当 index 是 0 时，self.label_num[0] 返回的是整数 0；当 index 是 1 时，返回的是整数 1
        # self.label_num[index] 返回的是一个Python 整数 (int)，而不是一个 NumPy 数组。
        # np.array(self.label_num[index]) 的作用是再次将这个单个的 Python 整数，封装成一个NumPy 数组。这个新的NumPy数组是一个0-维数组（或称标量数组），例如np.array(0) 结果是array(0)

        # 上面的工作是将label_num加载进来
        # label_num本身就是数组，赋值给self.label_num后依然为数组。
        # 下面则是将self.label_num数组中的元素，按照index索引取出来。
        label_num = np.array(self.label_num[index])
        # np.loadtxt()函数在构建文件路径时会用到这个label_num。无论是Python整数0还是0-维NumPy数组array(0)，它们都可以被 %d 格式化为字符串 "0"。
        data_read = np.loadtxt(os.path.join(DATASET_DIR, f'ImageData{label_num}.txt'),
                               delimiter=',')
        # 为什么要将形状重塑为这样的格式？意思是样本数为54，特征数为601吗？
        # 再者之前的形状不是(665, 1080)吗？将这些数据样本都读取进来之后，样本总量是718200.而将其进行形状重塑后，(54,601)的样本总量是32454.
        # 54代表了54个不同的“通道”或“特征维度”，601代表了每个通道的时间步长或特征值。(每个通道在601个时间点上的测量值，或者每个通道有601个高级特征)
        data_read = data_read.reshape([54, 601])

        # 增加1维度的原因:在深度学习中，尤其对于卷积神经网络（CNN），输入数据通常期望是 (Batch_Size, Channels, Height, Width) 或 (Batch_Size, Channels, Length) 这样的格式。
        # 1：代表一个样本（或者说一个“批次”中只有当前这一个样本）。
        # 18：代表当前组的通道数。
        # 601：代表每个通道的时间步长或特征维度。
        # 这里的`data_read_1_mean`, `data_read_1_std`等是在当前所切分的训练集(防止数据泄露)上计算的全局统计量。
        # 对它们进行独立归一化可以更好地保留每组内部的特征分布，而不是将所有54个通道混合起来用一个全局的均值和标准差归一化。
        data_read1 = (data_read[0:18, :].reshape(1, 18, 601) - data_read_1_mean) / data_read_1_std
        data_read2 = (data_read[18:36, :].reshape(1, 18, 601) - data_read_2_mean) / data_read_2_std
        data_read3 = (data_read[36:54, :].reshape(1, 18, 601) - data_read_3_mean) / data_read_3_std
        data_read = np.hstack([data_read1.reshape(18, 601), data_read2.reshape(18, 601), data_read3.reshape(18, 601)])
        data_read = data_read.reshape([6, 3, 1803])
        data = torch.Tensor(data_read)
        # 原始标签为 {1, 2}，需映射为 {0, 1} 以匹配 num_classes=2
        label = np.array(self.label[index] - 1, dtype=np.int64)
        label = torch.from_numpy(label)
        return data, label


class subDataset_test(Dataset):
    # 初始化，定义数据内容和标签
    def __init__(self, label, label_num):
        self.label = label
        self.label_num = label_num

    # 返回数据集大小
    def __len__(self):
        return len(self.label)

    # 得到数据内容和标签
    def __getitem__(self, index):
        label_num = np.array(self.label_num[index])
        data_read = np.loadtxt(os.path.join(DATASET_DIR, f'ImageData{label_num}.txt'),
                               delimiter=',')
        data_read = data_read.reshape([54, 601])
        data_read1 = (data_read[0:18, :].reshape(1, 18, 601) - data_read_1_mean) / data_read_1_std
        data_read2 = (data_read[18:36, :].reshape(1, 18, 601) - data_read_2_mean) / data_read_2_std
        data_read3 = (data_read[36:54, :].reshape(1, 18, 601) - data_read_3_mean) / data_read_3_std
        data_read = np.hstack([data_read1.reshape(18, 601), data_read2.reshape(18, 601), data_read3.reshape(18, 601)])
        data_read = data_read.reshape([6, 3, 1803])
        data = torch.Tensor(data_read)
        # 原始标签为 {1, 2}，需映射为 {0, 1}
        label = np.array(self.label[index] - 1, dtype=np.int64)
        label = torch.from_numpy(label)
        return data, label

"""
subDataset_train 和 subDataset_test 在代码结构上完全相同，但它们在实际运行时处理的数据和使用的归一化参数来源是不同的：
(1)它们分别处理训练集和测试集的样本。
(2)它们都使用当前交叉验证折的训练集计算出来的全局均值和标准差进行数据归一化。
"""

# 未调用
def plot_loss_acc_cure(epoch_list, loss_list, acc_list):
    plt.plot(epoch_list, loss_list)
    plt.plot(epoch_list, acc_list)
    plt.xlabel('Number of Epoch')
    plt.ylabel('loss and val_acc')
    plt.savefig('/root/data1/xiugao/loss_acc.png')
    plt.show()

# 未调用
# 绘制训练损失、验证损失、训练准确率和验证准确率在同一个图上，使用双Y轴，更加清晰地展示训练动态。
def plot_2(epoch_list, loss_list, loss_val_list, acc_train_list, acc_val_list):
    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()
    line1 = ax1.plot(epoch_list, loss_list, label='train_loss', color='blue')
    line2 = ax1.plot(epoch_list, loss_val_list, label='val_loss', color='darkviolet')
    line3 = ax2.plot(epoch_list, acc_train_list, label='train_acc', color='orangered')
    line4 = ax2.plot(epoch_list, acc_val_list, label='val_acc', color='forestgreen')
    ax1.set_xlabel('epoch', fontdict={'size': 16})
    ax1.set_ylabel('loss', fontdict={'size': 16})
    ax2.set_ylabel('acc', fontdict={'size': 16})
    lines = line1 + line2 + line3 + line4
    LABELS = [h.get_label() for h in lines]
    plt.legend(lines, LABELS, bbox_to_anchor=(0.5, 1.0), loc=8, ncol=10)
    # plt.savefig('/home/jxy/PycharmProjects/jxy01/CSM+PD+HC数据/deep/loss_acc.png')
    plt.show()


def plot_confusion_matrix(confusion_matrix, save_path=None, title='Confusion Matrix'):
    FP = confusion_matrix.sum(axis=0) - np.diag(confusion_matrix)
    FN = confusion_matrix.sum(axis=1) - np.diag(confusion_matrix)
    TP = np.diag(confusion_matrix)
    TN = confusion_matrix.sum() - (FP + FN + TP)
    FP = FP.astype(float)
    FN = FN.astype(float)
    TP = TP.astype(float)
    TN = TN.astype(float)
    ACC = (TP + TN) / (TP + FP + FN + TN)
    TPR = TP / (TP + FN)
    TNR = TN / (TN + FP)
    PPV = TP / (TP + FP)
    NPV = TN / (TN + FN)

    print("ACC:", np.round(ACC, 4), "mean:", np.round(np.mean(ACC), 4))
    print("SEN:", np.round(TPR, 4), "mean:", np.round(np.mean(TPR), 4))
    print("SPF:", np.round(TNR, 4), "mean:", np.round(np.mean(TNR), 4))
    print("PPV:", np.round(PPV, 4), "mean:", np.round(np.mean(PPV), 4))
    print("NPV:", np.round(NPV, 4), "mean:", np.round(np.mean(NPV), 4))

    # --------------------绘制混淆矩阵--------------------#
    classes = ['CSM', 'PS']
    classNumber = 2
    plt.figure(figsize=(8, 6))
    plt.imshow(confusion_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    thresh = confusion_matrix.max() / 2.
    iters = np.reshape([[[m, n] for n in range(classNumber)] for m in range(classNumber)], (confusion_matrix.size, 2))
    for m, n in iters:
        if m == n and confusion_matrix[m, n] > 20:
            plt.text(n, m, format(confusion_matrix[m, n]), va='center', ha='center', color='white', fontsize=12)
        else:
            plt.text(n, m, format(confusion_matrix[m, n]), va='center', ha='center', fontsize=12)
    plt.ylabel('True label', fontsize=12)
    plt.xlabel('Predicted label', fontsize=12)
    plt.title(title, fontsize=14)
    plt.tight_layout()
    
    # 保存图像
    if save_path is None:
        save_dir = '/root/data1/xiugao/EL_result_sheets'
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'confusion_matrix_resnet_edl.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Confusion matrix saved to: {save_path}')
    
    # 只有在有显示环境时才显示图像
    if os.environ.get('DISPLAY', '') != '':
        plt.show()
    else:
        plt.close()  # 关闭图像以释放内存


def cal_acc(confusion_matrix):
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


def auc_single(y_true, y_score):
    n_classes = 2
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_score[:, i])
        roc_auc[i] = sklearn_auc(fpr[i], tpr[i])
    roc_auc = list(roc_auc.values())
    roc_auc = np.array(roc_auc)
    print("AUC:", np.round(roc_auc, 4), "mean:", np.round(np.mean(roc_auc), 4))
    return roc_auc

# 绘制ROC曲线
def plot_roc_curve(y_true_one_hot, y_score, title='ROC Curve', save_path=None):
    """
    根据给定的真实标签(one-hot)和预测分数绘制ROC曲线。
    """
    n_classes = y_true_one_hot.shape[1]
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_one_hot[:, i], y_score[:, i])
        roc_auc[i] = sklearn_auc(fpr[i], tpr[i])

    plt.figure(figsize=(8, 6))
    colors = ['aqua', 'darkorange'] # 为每个类别指定颜色
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], color=colors[i], lw=2,
                 label=f'ROC curve of class {i} (area = {roc_auc[i]:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title, fontsize=14)
    plt.legend(loc="lower right")
    
    # 保存图像
    if save_path is None:
        save_dir = '/root/data1/xiugao/EL_result_sheets'
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'roc_curve_resnet_edl.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'ROC curve saved to: {save_path}')
    
    # 只有在有显示环境时才显示图像
    if os.environ.get('DISPLAY', '') != '':
        plt.show()
    else:
        plt.close()  # 关闭图像以释放内存


# 计算校准指标：ECE、MCE、Brier Score，并绘制可靠性图（最大概率分箱）
# 支持按置信度分位数做自适应分箱，减小小样本 bin 抖动。
def _bin_stats_maxprob(probs: np.ndarray, true_one_hot: np.ndarray, n_bins: int = 15, adaptive_bins: bool = True):
    # probs: (N, C), true_one_hot: (N, C)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    true_labels = true_one_hot.argmax(axis=1)
    correctness = (predictions == true_labels).astype(np.float64)

    if adaptive_bins and len(confidences) > 0:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bins = np.unique(np.quantile(confidences, quantiles))
        if len(bins) < 2:
            bins = np.array([0.0, 1.0])
    else:
        bins = np.linspace(0.0, 1.0, n_bins + 1)

    bin_ids = np.digitize(confidences, bins, right=True)
    bin_acc, bin_conf, bin_cnt = [], [], []
    for b in range(1, len(bins)):
        mask = (bin_ids == b)
        if np.any(mask):
            bin_cnt.append(int(mask.sum()))
            bin_acc.append(float(correctness[mask].mean()))
            bin_conf.append(float(confidences[mask].mean()))
        else:
            bin_cnt.append(0)
            mid = (bins[b-1] + bins[b]) / 2.0
            bin_acc.append(0.0)
            bin_conf.append(float(mid))
    bin_acc = np.array(bin_acc)
    bin_conf = np.array(bin_conf)
    bin_cnt = np.array(bin_cnt)
    return bin_acc, bin_conf, bin_cnt


def compute_calibration_metrics(probs: np.ndarray, true_one_hot: np.ndarray, n_bins: int = 15, adaptive_bins: bool = True):
    bin_acc, bin_conf, bin_cnt = _bin_stats_maxprob(probs, true_one_hot, n_bins, adaptive_bins)
    N = max(1, int(bin_cnt.sum()))
    ece = np.sum((bin_cnt / N) * np.abs(bin_acc - bin_conf))
    mce = np.max(np.abs(bin_acc - bin_conf)) if len(bin_acc) > 0 else 0.0
    # Multiclass Brier score
    brier = float(np.mean(np.sum((probs - true_one_hot) ** 2, axis=1)))
    return ece, mce, brier, (bin_acc, bin_conf, bin_cnt)


def plot_reliability_diagram(probs: np.ndarray, true_one_hot: np.ndarray, n_bins: int = 15, title: str = 'Reliability Diagram', save_path: str = None, adaptive_bins: bool = True, show_counts: bool = True):
    bin_acc, bin_conf, bin_cnt = _bin_stats_maxprob(probs, true_one_hot, n_bins, adaptive_bins)
    # 仅绘制非空桶
    non_empty = bin_cnt > 0
    plt.figure()
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly calibrated')
    plt.plot(bin_conf[non_empty], bin_acc[non_empty], marker='o', label='Model')
    if show_counts:
        for x, y, c in zip(bin_conf[non_empty], bin_acc[non_empty], bin_cnt[non_empty]):
            plt.text(x, y, str(int(c)), fontsize=8, ha='center', va='bottom')
    plt.xlabel('Confidence')
    plt.ylabel('Accuracy')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    # Save to file when running headless; otherwise show interactively
    if save_path is None:
        save_dir = '/root/data1/xiugao/EL_result_sheets'
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'reliability_diagram_resnet_edl.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Reliability diagram saved to: {save_path}')
    
    # Only attempt to show if a display exists
    if os.environ.get('DISPLAY', '') != '':
        plt.show()
    else:
        plt.close()  # 关闭图像以释放内存

# ---------------- Temperature Scaling ---------------- #
def _softmax_np(logits: np.ndarray) -> np.ndarray:
    logits = logits - np.max(logits, axis=1, keepdims=True)
    expv = np.exp(logits)
    return expv / np.sum(expv, axis=1, keepdims=True)

def temperature_scale(probs: np.ndarray, true_one_hot: np.ndarray, max_iter: int = 200) -> (np.ndarray, float):
    eps = 1e-12
    logits = np.log(np.clip(probs, eps, 1.0))
    labels = true_one_hot.argmax(axis=1)
    T = 1.0
    lr = 0.05
    for _ in range(max_iter):
        scaled = logits / T
        p = _softmax_np(scaled)
        diff = p.copy()
        diff[np.arange(len(labels)), labels] -= 1.0
        grad = -np.sum(diff * (logits / (T * T)), axis=1).mean()
        T_new = max(1e-3, T - lr * grad)
        if abs(T_new - T) < 1e-6:
            break
        T = T_new
    scaled_probs = _softmax_np(logits / T)
    return scaled_probs, float(T)

def setup_seed(seed):
    # 确保实验的可复现性
    torch.manual_seed(seed)  # 为CPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # 为所有GPU设置随机种子
    torch.cuda.manual_seed(seed)  # 为当前GPU设置随机种子
    np.random.seed(seed)  # 为numpy设置随机种子
    random.seed(seed)  # 为Python内置random模块设置随机种子
    torch.backends.cudnn.deterministic = True  # 确保每次运行CUDNN算法时，其结果一致
    torch.backends.cudnn.benchmark = False  # 禁用CUDNN的自动寻找最佳算法，以确保实验的可复现性

# EDL旨在让模型不仅给出预测，还能量化其对预测的“信念”或“不确定性”。它通过将模型输出转换为狄利克雷分布的参数（alpha）来实现这一点。
class evidential_loss(nn.Module):
    # __init__ 方法的唯一目的是初始化新创建的实例。它负责接收创建实例时需要的初始参数，并将这些参数存储为实例的属性 (self.attribute_name)。
    def __init__(self, num_classes, annealing_step):
        super(evidential_loss, self).__init__()
        self.num_classes = num_classes
        self.annealing_step = annealing_step  # 退火步数，用于平衡分类损失和KL散度
        self.softplus = nn.Softplus()  # Softplus激活函数，用于将模型输出转换为非负的证据（evidence）


    # 计算狄利克雷分布与无信息先验（Dirichlet(1,...,1)）之间的KL散度
    # 这是EDL中正则化不确定性的关键部分
    # keepdim=True (或者在 NumPy 中是 keepdims=True) 是用于数组或张量（Tensor）操作中的一个参数，它的核心作用是保留操作后被聚合或减少的维度。
    # 当你对一个多维数组或张量进行归约（reduction）操作时（比如求和 sum、求平均 mean、求最大值 max、求最小值 min 等），通常会指定一个 axis (或 dim) 参数来指示在哪一个维度上进行操作。
    # 默认行为（keepdim=False 或不指定）：被操作的维度会从结果的形状中“挤压掉”（squeezed out），导致结果的维度数量减少。
    # keepdim=True 的行为：被操作的维度不会被挤压掉，而是会保留为一个长度为 1 的维度。这意味着结果的维度数量与原始张量的维度数量保持一致。
    # 针对哪个维度进行 keepdim=True操作，那么最终的shape中哪个维度的位置就会变为1

    # axis=0 (行维度)：将所有行的相同列索引的元素相加。
    # axis=1 (列维度)：将所有列的相同行索引的元素相加。
    def kl_divergence(self, alpha, num_classes):
        # 计算狄利克雷分布与无信息先验（Dirichlet(1,...,1)）之间的KL散度
        # 这是EDL中正则化不确定性的关键部分
        ones = torch.ones([1, num_classes], dtype=torch.float32)
        sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
        # 第一项：Gamma函数相关
        first_term = (
            torch.lgamma(sum_alpha)
            - torch.lgamma(alpha).sum(dim=1, keepdim=True)
            + torch.lgamma(ones).sum(dim=1, keepdim=True)
            - torch.lgamma(ones.sum(dim=1, keepdim=True))
        )
        # 第二项：digamma函数（Gamma函数的对数导数）相关
        second_term = (
            (alpha - ones)
            .mul(torch.digamma(alpha) - torch.digamma(sum_alpha))
            .sum(dim=1, keepdim=True)
        )
        kl = first_term + second_term
        return kl

    # EDL损失的核心计算逻辑
    def edl_loss(self, func, y, alpha, epoch_num):
        S = torch.sum(alpha, dim=1, keepdim=True)  # S为迪利克雷分布的强度（总证据量）(S为迪利克雷分布的长度)

        # 分类损失项（负对数似然项的变体）
        # func(S) - func(alpha) 是一个关键项，当 func 为 digamma 时，与标准的分类损失相似。
        A = torch.sum(y * (func(S) - func(alpha)), dim=1, keepdim=True)

        # 退火系数，逐渐增加KL散度的权重
        # 0 -> 1，在 annealing_step 达到最大值1
        annealing_coef = torch.min(
            torch.tensor(1.0, dtype=torch.float32),
            torch.tensor(epoch_num / self.annealing_step, dtype=torch.float32),
        )

        # KL散度项，用于惩罚不确定性过高的预测
        # kl_alpha 是一个修正后的alpha，用于计算KL散度，以惩罚与真实标签不一致的证据。
        kl_alpha = (alpha - 1) * (1 - y) + 1
        kl_div = annealing_coef * self.kl_divergence(kl_alpha, self.num_classes)
        # kl_div = self.kl_divergence(kl_alpha, self.num_classes)
        return A + kl_div

    def edl_digamma_loss(self, alpha, target, epoch_num):
        # 使用digamma函数作为edl_loss中的func
        loss = self.edl_loss(torch.digamma, target, alpha, epoch_num)
        return torch.mean(loss)


    def get_loss(self, evidences, target, epoch_num):
        # 处理多个证据源（如果模型有多个输出），这里只有一个证据源
        loss_acc = 0.0
        for v in range(len(evidences)):
            alpha = evidences[v] + 1  # alpha为狄利克雷分布的参数（证据（evidence）转换为狄利克雷分布参数 alpha = evidence + 1）
            loss_acc += self.edl_digamma_loss(alpha, target, epoch_num)
        loss_acc = loss_acc / len(evidences)
        return loss_acc


    def get_evidence_loss(self, pred, target, epoch_num):
        # 使用Softplus激活函数, 得到证据evidence(通过Softplus将模型原始输出转换为证据 (evidence))
        evidence = self.softplus(pred)

        target = target.to(torch.int64)
        # 将标签转换为one-hot的形式(将标签转换为one-hot编码)
        target = F.one_hot(target, self.num_classes)

        # 计算损失
        loss_evi = self.get_loss([evidence], target, epoch_num=epoch_num)
        return loss_evi

"""
evidential_loss 的核心思想是，模型不再直接预测概率，而是预测每个类别的“证据”（evidence）。这些证据通过 softplus 函数确保非负，然后加上1得到狄利克雷分布的参数 alpha。alpha 的值越大，表示对该类别的信念越强。
损失函数包含两部分：一部分是类似于交叉熵的分类项，另一部分是KL散度正则化项，用于惩罚模型在正确类别上证据不足（不确定性高）的情况，其权重会随着训练 epoch 逐渐增加（退火）。
"""

if __name__ == '__main__':
    start = time.time()
    print("start searching at ", time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start)))

    # 随机种子设置
    random_integer = 42
    setup_seed(random_integer)
    print('seed:', random_integer)
    
    acc_best = 0
    resnet_param_count = None
    # 只跑70
    for step in range(70, 75, 5):
        # 实例化证据损失函数
        # 因为 num_classes 和 annealing_step 是这个损失函数对象最基本的、全局的配置参数。这些是整个生命周期中都不会改变的实例属性。
        # 一旦这些参数在 __init__ 中被存储为实例属性（例如 self.num_classes 和 self.annealing_step），那么这个实例的所有其他方法都可以通过 self. 前缀来访问它们。
        criterion = evidential_loss(num_classes=2, annealing_step=step)

        # 指定使用第一块GPU
        os.environ[
            "CUDA_VISIBLE_DEVICES"] = '0'
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda:0"

        # 将损失函数移动到GPU上
        criterion = criterion.to(device)

        batch_size = 16
        num_classes = 2
        num_epoch = 100  # 每折交叉验证的训练轮数
        step_best = 70

        # 用于聚合交叉验证结果的变量(所有折)
        final_matrix = 0  # 累积混淆矩阵
        final_acc = {}  # 存储每折的准确率
        final_auc = {}  # 存储每折的AUC
        final_confusion_matrix = {}  # 存储每折的混淆矩阵
        # final_labels 和 final_probability 用于累积所有折的真实标签和模型输出概率，以便计算全局AUC
        final_labels = np.zeros([1, 2])  # 累积所有测试样本的真实标签（one-hot）
        final_probability = np.zeros([1, 2])  # 累积所有测试样本的模型输出（证据转换为概率）
        
        # ================ Stage 1: 保存每折的预测结果 ================ #
        fold_predictions = {}  # 存储每折的预测概率
        fold_true_labels = {}  # 存储每折的真实标签

        # 创建Excel工作簿用于保存概率值（若不存在则新建）
        path = (
            '/root/data1/xiugao/EL_result_sheets/'
            '%d-%d-resnet-概率值.xlsx' % (step, random_integer)
        )
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            wb = load_workbook(path)
        else:
            wb = Workbook()
            # 保留默认工作表，确保保存时至少有一个可见工作表
            wb.save(path)

        Label_all, group, id_num, label_num = get_y_label()
        n_splits = 10
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        SKF = 1  # 当前交叉验证的折数计数器

        resnet_train_epoch_times = []
        total_inference_time = 0.0
        total_inference_samples = 0

        # 记录每个epoch的训练/验证损失和准确率
        Loss1 = np.zeros((1, num_epoch))
        Loss1_val = np.zeros((1, num_epoch))
        acc_train1 = np.zeros((1, num_epoch))
        acc_val1 = np.zeros((1, num_epoch))

        # X: 这是数据矩阵或特征矩阵。split方法主要使用X来确定总样本数，并生成对应这些样本的索引。
        # 通常情况下，split方法本身并不会查看 X 的具体内容来决定如何划分，除非它需要基于特征值进行某种特定的分组（这对于标准的K折交叉验证器来说不常见）。 对于许多交叉验证器，X 的实际内容可以是一个占位符，只要它的长度与样本总数匹配即可。
        # 第一个Label_all 实际上是所有的样本标签（一个一维数组）。对于 StratifiedGroupKFold 而言，它在 X 位置上需要一个能够表示所有样本的数据结构，以便确定总样本数（即len(X)）。
        # 它的实际内容（标签值）对 StratifiedGroupKFold 划分索引的逻辑并无直接影响。
        for train_index, test_index in skf.split(Label_all, Label_all, group):
            net = ResNet()  # 实例化自定义的ResNet模型
            net = net.to(device)  # 将模型移动到指定设备（GPU）
            if resnet_param_count is None:
                resnet_param_count = sum(p.numel() for p in net.parameters() if p.requires_grad)
                print(f"[Parameters] ResNet branch trainable params: {resnet_param_count / 1e6:.4f}M ({resnet_param_count} params)")
            optimizer = optim.Adam(net.parameters(), lr=1e-3)  # 使用Adam优化器，学习率1e-3
            # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
            # 学习率调度器：当验证指标（这里是验证准确率）在`patience`个epoch内没有改善时，学习率会乘以`factor`（即降低一半）。`mode='max'`表示希望指标最大化。
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=25,
                                                                   threshold=1e-4, threshold_mode='abs', cooldown=0,
                                                                   min_lr=1e-5, eps=1e-8)
            print('------------------------------ skf=', SKF, '; step=', step, '------------------------------')
            y_train = Label_all[train_index]
            y_test = Label_all[test_index]
            id_num_train = id_num[train_index]  # 训练集ID (未直接使用)
            id_num_test = id_num[test_index]  # 测试集ID (未直接使用)
            label_num_train = label_num[train_index]  # 训练集标签编号
            label_num_test = label_num[test_index]  # 测试集标签编号

            # 数据归一化参数计算(遍历当前折的训练集所有样本，计算它们的均值和标准差)(这些归一化参数只从训练集数据中学习，然后应用于该折的训练集和测试集)
            data_read_1 = np.zeros([1, 18, 601])
            data_read_2 = np.zeros([1, 18, 601])
            data_read_3 = np.zeros([1, 18, 601])
        
            for i in range(len(label_num_train)):
                label_num1 = label_num_train[i]
                data_read1 = np.loadtxt(
                    r'/root/data1/xiugao/dataset_timeseries3/ImageData%d.txt' % label_num1,
                    delimiter=',')
                data_read = data_read1.reshape([1, 54, 601])
                data_read_1 = np.vstack([data_read_1, data_read[:, 0:18, :]])
                data_read_2 = np.vstack([data_read_2, data_read[:, 18:36, :]])
                data_read_3 = np.vstack([data_read_3, data_read[:, 36:54, :]])
            # 移除初始化时添加的第一行零数据
            data_read_1 = data_read_1[1:, :, :]
            data_read_2 = data_read_2[1:, :, :]
            data_read_3 = data_read_3[1:, :, :]
            # 针对每个数据段（0-18，18-36，36-54通道）独立计算均值和标准差，
            # `axis=(0, 2)` 表示在样本维度（0）和特征维度（2）上计算均值和标准差，`keepdims=True` 保持维度以便广播。
            data_read_1_mean = np.mean(data_read_1, axis=(0, 2), keepdims=True)
            data_read_1_std = np.std(data_read_1, axis=(0, 2), keepdims=True)
            data_read_2_mean = np.mean(data_read_2, axis=(0, 2), keepdims=True)
            data_read_2_std = np.std(data_read_2, axis=(0, 2), keepdims=True)
            data_read_3_mean = np.mean(data_read_3, axis=(0, 2), keepdims=True)
            data_read_3_std = np.std(data_read_3, axis=(0, 2), keepdims=True)

            # 数据集和数据加载器实例化
            # 使用当前折的标签和标签编号创建训练集和测试集对象
            train_dataset = subDataset_train(y_train, label_num_train)
            test_dataset = subDataset_test(y_test, label_num_test)
            # 创建数据加载器，用于批量加载数据
            train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=5, drop_last=False)
            test_dataloader = DataLoader(test_dataset, batch_size=len(y_test), shuffle=False, num_workers=0, drop_last=False)

            # 当前折的训练过程指标记录变量
            Loss = {}  # 存储每个epoch的训练损失
            Epoch = {}
            acc_train = {}  # 存储每个epoch的训练准确率
            acc_val = {}
            Loss_val = {}  # 存储验证集损失

            best_acc = 0  # 记录当前折的最佳验证准确率
            best_MATRIX = 0  # 记录当前折的最佳混淆矩阵
            best_epoch = 0  # 记录达到最佳准确率的epoch
            best_labels1 = np.zeros([1, 2])  # 临时变量，用于存储最佳epoch(达到最佳准确率)时的真实标签
            best_probability1 = np.zeros([1, 2])  # 临时变量，用于存储最佳epoch(达到最佳准确率)时的预测概率

            # 计算每个epoch的Loss[s], acc_train[s], Loss_val[s], acc_val[s]
            # epoch的初始值为0
            for epoch in range(num_epoch):
                s = epoch + 1  # 当前epoch计数器
                running_loss = 0.0  # 训练损失累积
                running_loss_val = 0.0  # 验证损失累积
                MATRIX_train = 0  # 训练集混淆矩阵累积
                MATRIX = 0  # 验证集混淆矩阵累积
                len_input = 0  # 训练集样本总数累积
                len_input_val = 0  # 验证集样本总数累积
                epoch_train_start = time.time()

                # 训练阶段
                for i, data in enumerate(train_dataloader):
                    inputs, labels = data  # 从train_dataloader中获取一个批次的数据(inputs)和对应的真实标签(labels)
                    net.train()  # 设置模型为训练模式（启用Dropout, BatchNorm等）
                    inputs, labels = inputs.to(device), labels.to(device)
                    len_input = len_input + len(inputs)  # 累积已处理的训练样本总数，用于后续计算平均损失和准确率
                    # `outputs` 接收 `x`，即模型最后一层全连接层的原始输出（logits）。在EDL中，这些原始输出将被softplus转换为证据。
                    # `outputs1` 接收 `x1`，即经过 Softmax 激活后的概率分布。
                    outputs, outputs1 = net(inputs)
                    # 在反向传播之前，将模型参数的梯度清零
                    optimizer.zero_grad()

                    loss = criterion.get_evidence_loss(outputs.cpu(), labels.cpu(), epoch)
                    loss.backward()  # 执行反向传播，计算损失函数关于模型所有可训练参数的梯度。
                    optimizer.step()  # 根据计算出的梯度更新模型参数。`optimizer`会根据其配置（如学习率、优化算法Adam）调整模型的权重。
                    running_loss += loss.item()  # 将当前批次的损失值累加到`running_loss`。`.item()` 用于从单个张量中提取Python数字。

                    # 计算训练集预测类别和混淆矩阵
                    # # `torch.max(outputs1, 1)` 在 `outputs1`（Softmax概率）的第二个维度（dim=1，即类别维度）上找到最大值。
                    # 返回两个值：最大值（概率）和最大值对应的索引（即预测类别）。我们只需要预测类别，所以用 `_` 忽略概率。
                    _, predicted = torch.max(outputs1, 1)

                    # 计算当前批次的(训练集)混淆矩阵。
                    # `labels.cpu().numpy()` 将真实标签从GPU移回CPU并转换为NumPy数组。
                    # `predicted.cpu().numpy()` 将预测类别从GPU移回CPU并转换为NumPy数组。
                    # `labels=[0, 1, 2]` 明确指定了类别的顺序，确保混淆矩阵的行/列对应正确。
                    cnf_matrix = confusion_matrix(labels.cpu().numpy(), predicted.cpu().numpy(), labels=[0, 1])
                    MATRIX_train = MATRIX_train + np.array(cnf_matrix)

                epoch_train_end = time.time()
                resnet_train_epoch_times.append(epoch_train_end - epoch_train_start)

                # 一个epoch的训练结束后，记录该epoch的平均训练损失和准确率
                Loss[s] = running_loss / len_input  # 计算并存储本epoch的平均训练损失
                Epoch[s] = epoch  # 存储当前epoch编号
                acc_train[s] = cal_acc(MATRIX_train)  # 调用`cal_acc`函数，基于累积的`MATRIX_train`计算并存储本epoch的平均训练准确率。

                # 验证阶段
                # 在验证阶段不计算梯度
                with torch.no_grad():
                    for j, data in enumerate(test_dataloader):
                        inputs, labels = data
                        inputs, labels = inputs.to(device), labels.to(device)
                        len_input_val = len_input_val + len(inputs)

                        net.eval()  # 设置模型为评估模式
                        inference_batch_start = time.time()
                        outputs, outputs1 = net(inputs)  # 前向传播
                        inference_batch_end = time.time()
                        total_inference_time += (inference_batch_end - inference_batch_start)
                        total_inference_samples += len(inputs)

                        # 将真实标签转换为one-hot编码，用于AUC计算
                        one_hot = torch.zeros(len(y_test), num_classes).long()
                        labels1 = one_hot.scatter_(dim=1, index=labels.cpu().unsqueeze(dim=1),
                                                   src=torch.ones(len(y_test), num_classes).long())

                        # 计算验证集损失
                        loss = criterion.get_evidence_loss(outputs.cpu(), labels.cpu(), epoch)
                        running_loss_val += loss.item()

                        # 计算当前批次的验证集混淆矩阵，并计算验证集准确率
                        _, predicted = torch.max(outputs1, 1)
                        cnf_matrix = confusion_matrix(labels.cpu().numpy(), predicted.cpu().numpy(), labels=[0, 1])
                        MATRIX = MATRIX + np.array(cnf_matrix)
                        acc_val[s] = cal_acc(MATRIX)

                        # acc_val[s]为测试集/验证集的当前epoch的准确率
                        # best_acc是记录当前折中100个epoch中的最佳准确率
                        if np.array(acc_val[s]) >= best_acc:
                            best_acc = np.array(acc_val[s])
                            best_epoch = epoch
                            best_MATRIX = MATRIX

                            best_labels = np.array(labels1)  # 保存当前折的最佳真实标签
                            best_probability = outputs1.cpu().numpy()  # 保存当前折的最佳预测概率

                            best_classes = labels.cpu().numpy()  # 真实类别
                            best_predicted = predicted.cpu().numpy()  # 预测类别

                            best_model = copy.deepcopy(net)  # 深度复制当前模型的参数

                scheduler.step(cal_acc(MATRIX))  # 学习率调度器根据验证准确率更新
                Loss_val[s] = running_loss_val / len_input_val  # 平均验证损失
                print('epoch:', epoch, '------',
                      'loss_train:', np.round(Loss[s], 4), '------',
                      'acc_train:', np.round(acc_train[s], 4), '------',
                      'loss_val:', np.round(Loss_val[s], 4), '------',
                      'acc_val:', np.round(acc_val[s], 4), '------')

            # 将当前折的训练/验证指标转换为数组
            Loss = Loss.values()
            Loss = list(Loss)
            Loss = np.array(Loss)

            Epoch = Epoch.values()
            Epoch = list(Epoch)
            Epoch = np.array(Epoch)

            Loss_val = Loss_val.values()
            Loss_val = list(Loss_val)
            Loss_val = np.array(Loss_val)

            acc_train = acc_train.values()
            acc_train = list(acc_train)
            acc_train = np.array(acc_train)

            acc_val = acc_val.values()
            acc_val = list(acc_val)
            acc_val = np.array(acc_val)

            Epoch_each = np.reshape(Epoch, (1, num_epoch))
            Loss_each = np.reshape(Loss, (1, num_epoch))
            Loss_val_each = np.reshape(Loss_val, (1, num_epoch))
            acc_train_each = np.reshape(acc_train, (1, num_epoch))
            acc_val_each = np.reshape(acc_val, (1, num_epoch))

            # Loss1, Loss1_val, acc_val1, acc_train1 是在交叉验证for循环之前初始化的，并且只初始化一次，全部为零。(全局变量)
            # Loss, Loss_val, acc_train, acc_val 是在每一折交叉验证 `for每一折交叉验证for循环的内部被初始化的（作为空字典{}）(局部变量)
            # Loss1将存储所有10折的epoch级损失的总和。例如，Loss1[0]是10次运行中第一个epoch损失的总和。
            # Loss(小写)是当前折所有epoch的损失集合。
            # 以便后续计算平均曲线
            Loss1 = Loss1 + Loss
            Loss1_val = Loss1_val + Loss_val
            acc_val1 = acc_val1 + acc_val
            acc_train1 = acc_train1 + acc_train

            # 累积当前折的最佳混淆矩阵到总的混淆矩阵
            final_matrix = final_matrix + best_MATRIX
            print('skf=', SKF, ' best_acc=', best_acc)
            print('best matrix:')
            print(best_MATRIX)

            # 累积当前折的最佳预测结果（概率），标签是存储的真实标签
            best_labels1 = np.vstack([best_labels1, best_labels])
            final_labels = np.vstack([final_labels, best_labels])
            best_probability1 = np.vstack([best_probability1, best_probability])
            final_probability = np.vstack([final_probability, best_probability])
            
            # ================ Stage 1: 保存每折的预测结果 ================ #
            # 将当前折的最佳预测结果保存到字典中
            fold_predictions[SKF] = best_probability.copy()
            fold_true_labels[SKF] = best_labels.copy()

            # 存储当前折的最佳准确率、AUC和混淆矩阵(当前折的最佳准确率best_acc)
            final_acc[SKF] = best_acc
            final_auc[SKF] = np.round(np.mean(auc_single(best_labels, best_probability)), 4)
            final_confusion_matrix[SKF] = best_MATRIX

            # 保存当前折的最佳模型（包含随机种子信息）
            model_save_dir = '/root/data1/xiugao/EL_model_save'
            os.makedirs(model_save_dir, exist_ok=True)
            model_path = os.path.join(model_save_dir, f'resnet_EL_87_seed{random_integer}_fold{SKF}.pth')
            torch.save(best_model.state_dict(), model_path)
            print(f'Model weights saved to: {model_path}')

            # 保存概率值到Excel
            sheet_name = f'skf{SKF}'
            ws = wb.create_sheet(title=sheet_name)
            # # 以原始标签呈现列顺序与含义：列1对应原始标签1，列2对应原始标签2
            # ws.append(['prob_label_1', 'prob_label_2'])
            for row in best_probability.tolist():
                ws.append(row)

            wb.save(path)

            SKF += 1  # 折数加1

        print('----------End----------')
        Epoch = np.reshape(Epoch, (1, num_epoch))
        print("\n正在绘制10折交叉验证的【总混淆矩阵】（校准前）...")
        save_dir = '/root/data1/xiugao/EL_result_sheets'
        os.makedirs(save_dir, exist_ok=True)
        confusion_matrix_path = os.path.join(save_dir, f'confusion_matrix_resnet_edl_seed{random_integer}_before_calibration.png')
        plot_confusion_matrix(final_matrix, save_path=confusion_matrix_path, title=f'ResNet-EDL Confusion Matrix (Seed {random_integer}, Before Calibration)')
        
        # 计算十折的AUC值(拿总十折的累计值进行计算)
        best_auc = auc_single(final_labels[1:, :], final_probability[1:, :])
        print("正在绘制10折交叉验证的【总ROC曲线】（校准前）...")
        roc_curve_path = os.path.join(save_dir, f'roc_curve_resnet_edl_seed{random_integer}_before_calibration.png')
        plot_roc_curve(final_labels[1:, :], final_probability[1:, :], title=f'ResNet-EDL ROC Curve (Seed {random_integer}, Before Calibration)', save_path=roc_curve_path)

        # final_acc是当前超参数下的十折的准确率，共10个数（即10个best_acc）
        final_acc = final_acc.values()
        final_acc = list(final_acc)
        final_acc = np.array(final_acc)
        print('final_acc:', final_acc.tolist())
        final_auc = final_auc.values()
        final_auc = list(final_auc)
        final_auc = np.array(final_auc)
        print('final_auc:', final_auc.tolist())
        print('seed:', random_integer)

        # final_best_acc 是基于当前超参数下的十折累计下来的final_matrix计算出的、代表**当前超参数（当前超参数（step）下10折总性能的准确率。
        final_best_acc = cal_acc(final_matrix)

        acc_best = final_best_acc
        final_acc1 = final_acc
        final_matrix1 = final_matrix
        final_probability1 = final_probability
        final_labels1 = final_labels
        final_auc1 = final_auc
        best_auc1 = best_auc
        step1 = step
        print('best ACC:', acc_best, 'best step', step1)

        # 保存最终的最佳模型权重（包含随机种子信息）
        print(f"\n正在保存最终最佳模型权重（随机种子: {random_integer}）...")
        final_model_save_dir = '/root/data1/xiugao/EL_model_save'
        os.makedirs(final_model_save_dir, exist_ok=True)
        
        # 创建一个新的模型实例并加载最佳权重
        final_best_model = ResNet()
        final_best_model = final_best_model.to(device)
        
        # 找到最佳折的模型权重文件并加载
        best_fold_acc = max(final_acc1)
        best_fold_idx = np.argmax(final_acc1) + 1  # +1 因为SKF从1开始
        best_model_path = os.path.join(final_model_save_dir, f'resnet_EL_87_seed{random_integer}_fold{best_fold_idx}.pth')
        
        if os.path.exists(best_model_path):
            final_best_model.load_state_dict(torch.load(best_model_path))
            final_model_path = os.path.join(final_model_save_dir, f'resnet_EL_87_seed{random_integer}_final_best.pth')
            torch.save(final_best_model.state_dict(), final_model_path)
            print(f'Final best model weights saved to: {final_model_path}')
            print(f'Best fold: {best_fold_idx}, Best accuracy: {best_fold_acc:.4f}')
        else:
            print(f'Warning: Best model file not found: {best_model_path}')
        
        # 保存模型权重汇总信息
        model_summary_path = os.path.join(final_model_save_dir, f'resnet_EL_87_seed{random_integer}_model_summary.txt')
        with open(model_summary_path, 'w', encoding='utf-8') as f:
            f.write(f"ResNet-EDL Model Summary (Seed: {random_integer})\n")
            f.write("=" * 50 + "\n")
            f.write(f"Random Seed: {random_integer}\n")
            f.write(f"Annealing Step: {step1}\n")
            f.write(f"Final Accuracy: {acc_best:.4f}\n")
            f.write(f"Final AUC: {np.mean(best_auc1):.4f}\n")
            f.write(f"Best Fold: {best_fold_idx}\n")
            f.write(f"Best Fold Accuracy: {best_fold_acc:.4f}\n")
            f.write("\nFold-wise Results:\n")
            f.write("-" * 30 + "\n")
            for i, (acc, auc) in enumerate(zip(final_acc1, final_auc1)):
                f.write(f"Fold {i+1}: ACC={acc:.4f}, AUC={auc:.4f}\n")
            f.write(f"\nModel Files:\n")
            f.write("-" * 30 + "\n")
            for i in range(1, 11):  # 10折
                fold_model_path = os.path.join(final_model_save_dir, f'resnet_EL_87_seed{random_integer}_fold{i}.pth')
                if os.path.exists(fold_model_path):
                    f.write(f"Fold {i}: {fold_model_path}\n")
            f.write(f"Final Best: {final_model_path}\n")
        print(f'Model summary saved to: {model_summary_path}')

        print('---------- *** End *** ----------')
        print('finals_step:', step1)
        print('finals_matrix:', final_matrix1)
        # 等价于print('final_acc:', acc_best)
        print('finals_acc:', cal_acc(final_matrix1))
        print('finals_acc_list:', final_acc1.tolist())
        print('finals_auc:', best_auc1)
        print('finals_auc_list:', final_auc1.tolist())

        # ================ 四阶段温度校准改进方案 ================ #
        
        # Stage 2: 评估未校准模型
        print("\n========== Stage 2: 评估未校准模型 ==========")
        probs_all = final_probability1[1:, :]
        labels_one_hot = final_labels1[1:, :]
        ece, mce, brier, _ = compute_calibration_metrics(probs_all, labels_one_hot, n_bins=15, adaptive_bins=True)
        print('未校准模型 -> ECE:', np.round(ece, 6), ' MCE:', np.round(mce, 6), ' Brier:', np.round(brier, 6))
        
        # 计算未校准模型的准确率和AUC
        uncalibrated_acc = cal_acc(final_matrix1)
        uncalibrated_auc = np.mean(best_auc1)
        print('未校准模型 -> ACC:', np.round(uncalibrated_acc, 4), ' AUC:', np.round(uncalibrated_auc, 4))
        
        save_dir = '/root/data1/xiugao/EL_result_sheets'
        os.makedirs(save_dir, exist_ok=True)
        save_before = os.path.join(save_dir, f'reliability_diagram_resnet_edl_seed{random_integer}_before_ts.png')
        plot_reliability_diagram(
            probs_all, labels_one_hot, n_bins=15,
            title=f'Reliability Diagram (ResNet-EDL, Seed {random_integer}, before TS)',
            save_path=save_before,
            adaptive_bins=True, show_counts=False
        )
        
        # Stage 3: 严谨的校准流程（交叉验证校准）
        print("\n========== Stage 3: 严谨的校准流程 ==========")
        print("使用Stage 1中保存的每折数据进行交叉验证校准...")
        
        # 交叉验证校准
        calibrated_probs_list = []
        calibrated_labels_list = []
        calibration_temperatures = {}
        
        for k in range(1, n_splits + 1):
            print(f"正在校准第 {k} 折...")
            
            # 当前折作为评估集
            eval_probs = fold_predictions[k]
            eval_labels = fold_true_labels[k]
            
            # 其他折作为校准集
            calib_probs_list = []
            calib_labels_list = []
            for j in range(1, n_splits + 1):
                if j != k:
                    calib_probs_list.append(fold_predictions[j])
                    calib_labels_list.append(fold_true_labels[j])
            
            # 合并校准集
            calib_probs = np.vstack(calib_probs_list)
            calib_labels = np.vstack(calib_labels_list)
            
            # 在校准集上找到最优温度
            calib_probs_ts, T_k = temperature_scale(calib_probs, calib_labels, max_iter=200)
            calibration_temperatures[k] = T_k
            
            # 将温度应用到评估集
            eps = 1e-12
            logits = np.log(np.clip(eval_probs, eps, 1.0))
            scaled_logits = logits / T_k
            eval_probs_ts = _softmax_np(scaled_logits)
            
            # 保存校准后的结果
            calibrated_probs_list.append(eval_probs_ts)
            calibrated_labels_list.append(eval_labels)
            
            print(f"第 {k} 折校准温度 T_{k}: {T_k:.6f}")
        
        # 合并所有校准后的结果
        final_calibrated_probs = np.vstack(calibrated_probs_list)
        final_calibrated_labels = np.vstack(calibrated_labels_list)
        
        # Stage 4: 评估校准后的模型
        print("\n========== Stage 4: 评估校准后的模型 ==========")
        ece_cal, mce_cal, brier_cal, _ = compute_calibration_metrics(
            final_calibrated_probs, final_calibrated_labels, n_bins=15, adaptive_bins=True
        )
        print('校准后模型 -> ECE:', np.round(ece_cal, 6), ' MCE:', np.round(mce_cal, 6), ' Brier:', np.round(brier_cal, 6))
        
        # 计算校准后的准确率和AUC
        calibrated_predictions = np.argmax(final_calibrated_probs, axis=1)
        calibrated_true_labels = np.argmax(final_calibrated_labels, axis=1)
        calibrated_matrix = confusion_matrix(calibrated_true_labels, calibrated_predictions, labels=[0, 1])
        calibrated_acc = cal_acc(calibrated_matrix)
        print("\n正在绘制校准后的【总混淆矩阵】...")
        confusion_matrix_calibrated_path = os.path.join(save_dir, f'confusion_matrix_resnet_edl_seed{random_integer}_after_calibration.png')
        plot_confusion_matrix(calibrated_matrix, save_path=confusion_matrix_calibrated_path, title=f'ResNet-EDL Confusion Matrix (Seed {random_integer}, After Calibration)')

        calibrated_auc = np.mean(auc_single(final_calibrated_labels, final_calibrated_probs))
        print("正在绘制校准后的【总ROC曲线】...")
        roc_curve_calibrated_path = os.path.join(save_dir, f'roc_curve_resnet_edl_seed{random_integer}_after_calibration.png')
        plot_roc_curve(final_calibrated_labels, final_calibrated_probs, title=f'ResNet-EDL ROC Curve (Seed {random_integer}, After Calibration)', save_path=roc_curve_calibrated_path)
        print('校准后模型 -> ACC:', np.round(calibrated_acc, 4), ' AUC:', np.round(calibrated_auc, 4))
        
        # 绘制校准后的可靠性图
        save_after = os.path.join(save_dir, f'reliability_diagram_resnet_edl_seed{random_integer}_after_ts.png')
        plot_reliability_diagram(
            final_calibrated_probs, final_calibrated_labels, n_bins=15,
            title=f'Reliability Diagram (ResNet-EDL, Seed {random_integer}, after TS)',
            save_path=save_after,
            adaptive_bins=True, show_counts=False
        )
        
        # 打印校准温度统计
        temps = list(calibration_temperatures.values())
        print(f"\n校准温度统计: 平均={np.mean(temps):.6f}, 标准差={np.std(temps):.6f}")
        print(f"温度范围: [{np.min(temps):.6f}, {np.max(temps):.6f}]")
        
        # 对比结果
        print("\n========== 校准效果对比 ==========")
        print(f"ECE改善: {ece:.6f} -> {ece_cal:.6f} (改善: {ece-ece_cal:.6f})")
        print(f"MCE改善: {mce:.6f} -> {mce_cal:.6f} (改善: {mce-mce_cal:.6f})")
        print(f"Brier改善: {brier:.6f} -> {brier_cal:.6f} (改善: {brier-brier_cal:.6f})")
        print(f"准确率变化: {uncalibrated_acc:.4f} -> {calibrated_acc:.4f} (变化: {calibrated_acc-uncalibrated_acc:.4f})")
        print(f"AUC变化: {uncalibrated_auc:.4f} -> {calibrated_auc:.4f} (变化: {calibrated_auc-uncalibrated_auc:.4f})")

        if resnet_train_epoch_times:
            avg_resnet_att = float(np.mean(resnet_train_epoch_times))
            print(f"[ATT] ResNet branch average training time: {avg_resnet_att:.4f} s/epoch "
                  f"(averaged across {len(resnet_train_epoch_times)} epochs)")
        if total_inference_samples > 0:
            avg_resnet_ait = float((total_inference_time / total_inference_samples) * 1000)
            print(f"[AIT] ResNet branch average inference time: {avg_resnet_ait:.4f} ms/sample "
                  f"(aggregated over {total_inference_samples} validation samples)")

        # step_best为70
        if step == step_best:
            sys.exit(0)





        # # final_best_acc 是基于 final_matrix 计算出的、代表**当前超参数（当前超参数（step）下10折总性能的准确率。
        # # acc_best则是记录所有超参数对应的准确率中（即每个超参数最终算出来的final_best_acc）的最佳值
        # if final_best_acc > acc_best:
        #     acc_best = final_best_acc
        #     final_acc1 = final_acc
        #     final_matrix1 = final_matrix
        #     final_probability1 = final_probability
        #     final_labels1 = final_labels
        #     final_auc1 = final_auc
        #     best_auc1 = best_auc
        #     step1 = step
        # print('best ACC:', acc_best, 'best step', step1)

    # print('---------- *** End *** ----------')
    # print('finals_step:', step1)
    # print('finals_matrix:', final_matrix1)
    # # 等价于print('final_acc:', acc_best)
    # print('finals_acc:', cal_acc(final_matrix1))
    # print('finals_acc_list:', final_acc1.tolist())
    # print('finals_auc:', best_auc1)
    # print('finals_auc_list:', final_auc1.tolist())
    #
    # # ---------------- Calibration Metrics (EDL evaluation) ---------------- #
    # probs_all = final_probability1[1:, :]
    # labels_one_hot = final_labels1[1:, :]
    # ece, mce, brier, _ = compute_calibration_metrics(probs_all, labels_one_hot, n_bins=15)
    # print('ECE:', np.round(ece, 6))
    # print('MCE:', np.round(mce, 6))
    # print('Brier:', np.round(brier, 6))
    # plot_reliability_diagram(probs_all, labels_one_hot, n_bins=15, title='Reliability Diagram (ResNet-EDL)')


