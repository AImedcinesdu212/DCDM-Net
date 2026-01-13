import pandas as pd
import torch
import torch.nn.functional as F
import numpy as np
import os
import matplotlib
# Use non-interactive backend when no GUI display is available (e.g., headless GPU servers)
if os.environ.get('DISPLAY', '') == '':
    matplotlib.use('Agg')
from matplotlib import pyplot as plt
from openpyxl.reader.excel import load_workbook
from sklearn.metrics import confusion_matrix, roc_curve, auc
import torch.distributions as distributions
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
import math

"""
这份代码的核心目标是：将两个独立模型（一个机器学习模型，一个深度学习模型）的预测结果，通过Deep Ensembles方法进行融合。它使用多个模型的预测概率进行集成，
通过平均预测和计算方差来估计不确定性，并根据它们过往的表现（准确率）赋予不同的话语权，最终形成一个更稳健、更可靠的综合决策。
"""

'''Deep Ensembles集成方法'''
# 使用Deep Ensembles方法进行模型集成，通过平均多个模型的预测来估计不确定性
def Deep_Ensembles_Fusion(probabilities_list, accuracies=None):
    """
    Deep Ensembles Fusion to realize Collaborative Decision Making (CDM).
    使用多个模型的预测概率进行集成，通过平均预测和计算方差来估计不确定性。
    """
    if not probabilities_list:
        raise ValueError("No probabilities provided for ensemble")
    
    # 将所有概率转换为tensor
    probs_tensors = [torch.tensor(probs) if not isinstance(probs, torch.Tensor) else probs 
                     for probs in probabilities_list]
    
    # 计算平均概率
    avg_probs = torch.mean(torch.stack(probs_tensors), dim=0)
    
    # 计算预测方差作为不确定性度量
    prob_variance = torch.var(torch.stack(probs_tensors), dim=0)
    uncertainty = torch.mean(prob_variance, dim=1)  # 平均每个样本的不确定性
    
    # 如果提供了准确率权重，进行加权平均
    if accuracies is not None and len(accuracies) == len(probabilities_list):
        weights = torch.tensor(accuracies, dtype=torch.float32)
        weights = weights / weights.sum()  # 归一化权重
        
        # 加权平均
        weighted_probs = torch.zeros_like(probs_tensors[0])
        for i, probs in enumerate(probs_tensors):
            weighted_probs += weights[i] * probs
        avg_probs = weighted_probs
    
    return avg_probs, uncertainty


'''自适应加权融合：根据模型的性能动态调整权重'''
# 使用Deep Ensembles方法，根据模型准确率进行加权融合
def Deep_Ensembles_Fusion_adaptive(probabilities_list, accuracies):
    """
    Deep Ensembles Fusion with adaptive weighting based on model accuracies.
    根据模型准确率进行加权融合的Deep Ensembles方法。
    """
    if not probabilities_list:
        raise ValueError("No probabilities provided for ensemble")
    
    if len(probabilities_list) != len(accuracies):
        raise ValueError("Number of probabilities must match number of accuracies")
    
    # 将所有概率转换为tensor
    probs_tensors = [torch.tensor(probs) if not isinstance(probs, torch.Tensor) else probs 
                     for probs in probabilities_list]
    
    # 根据准确率计算权重
    weights = torch.tensor(accuracies, dtype=torch.float32)
    weights = weights / weights.sum()  # 归一化权重
    
    # 加权平均
    weighted_probs = torch.zeros_like(probs_tensors[0])
    for i, probs in enumerate(probs_tensors):
        weighted_probs += weights[i] * probs
    
    # 计算预测方差作为不确定性度量
    prob_variance = torch.var(torch.stack(probs_tensors), dim=0)
    uncertainty = torch.mean(prob_variance, dim=1)  # 平均每个样本的不确定性
    
    return weighted_probs, uncertainty

# 调用部分被注销了
def compute_uncertainty(probabilities):
    entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-10), dim=1)
    return entropy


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


def cal_acc1(confusion_matrix):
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
    mean_sen = np.round(np.mean(TPR), 4)
    mean_spe = np.round(np.mean(TNR), 4)
    return mean_sen, mean_spe

# 代码未被调用，仅仅定义
def probabilities_to_alpha(p: torch.Tensor, c: float) -> torch.Tensor:
    # 将概率分布转换为 alpha 参数
    p += c
    return p

# 这里的输入probs，尽管变量名叫“概率”，但在这套理论框架下，我们将其视为模型为每个类别收集到的原始“证据(Evidence, E)”
def softmax_to_dirichlet(probs):
    adjusted_probs = (probs)
    alpha = adjusted_probs + 1
    dirichlet = distributions.Dirichlet(alpha)
    return dirichlet


def get_y_label():
    multi_class = pd.read_excel(r'/root/data1/xiugao4/label.xlsx',
                                sheet_name='Sheet1', header=0, skiprows=0)
    label = np.array(multi_class.iloc[:, 0])
    group = np.array(multi_class.iloc[:, 1])
    id1 = np.array(multi_class.iloc[:, 2])
    label_num = np.array(multi_class.iloc[:, 3])
    return label, group, id1, label_num


def plot_confusion_matrix(confusion_matrix):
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

    # --------------------绘制混淆矩阵--------------------#
    classes = ['CSM', 'PS']
    classNumber = 2
    plt.figure()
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
    plt.tight_layout()
    # plt.savefig('/home/jxy/PycharmProjects/jxy01/CSM+PD+HC数据/deep/confusion_matrix.png')
    plt.show()


def auc_single(y_true, y_score):
    n_classes = 2
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    roc_auc = list(roc_auc.values())
    roc_auc = np.array(roc_auc)
    print("AUC:", np.round(roc_auc, 4), "mean:", np.round(np.mean(roc_auc), 4))
    return roc_auc

# 绘制ROC曲线
def plot_roc_curve(y_true_one_hot, y_score, title='ROC Curve'):
    """
    根据给定的真实标签(one-hot)和预测分数绘制ROC曲线。
    """
    n_classes = y_true_one_hot.shape[1]
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_one_hot[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure()
    colors = ['aqua', 'darkorange'] # 为每个类别指定颜色
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], color=colors[i], lw=2,
                 label=f'ROC curve of class {i} (area = {roc_auc[i]:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.show()


# ---------------- Calibration Metrics (EDL-related fusion evaluation) ---------------- #
def _bin_stats_maxprob(probs: np.ndarray, true_one_hot: np.ndarray, n_bins: int = 15, adaptive_bins: bool = True):
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    true_labels = true_one_hot.argmax(axis=1)
    correctness = (predictions == true_labels).astype(np.float64)

    if adaptive_bins and len(confidences) > 0:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bins = np.unique(np.quantile(confidences, quantiles))
        # 至少保证两个边界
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
    return np.array(bin_acc), np.array(bin_conf), np.array(bin_cnt)

def compute_calibration_metrics(probs: np.ndarray, true_one_hot: np.ndarray, n_bins: int = 15, adaptive_bins: bool = True):
    bin_acc, bin_conf, bin_cnt = _bin_stats_maxprob(probs, true_one_hot, n_bins, adaptive_bins)
    N = max(1, int(bin_cnt.sum()))
    ece = np.sum((bin_cnt / N) * np.abs(bin_acc - bin_conf))
    mce = np.max(np.abs(bin_acc - bin_conf)) if len(bin_acc) > 0 else 0.0
    brier = float(np.mean(np.sum((probs - true_one_hot) ** 2, axis=1)))
    return ece, mce, brier, (bin_acc, bin_conf, bin_cnt)

def plot_reliability_diagram(probs: np.ndarray, true_one_hot: np.ndarray, n_bins: int = 15, title: str = 'Reliability Diagram (CDM)', save_path: str = None, adaptive_bins: bool = True, show_counts: bool = False, seed: int = None):
    bin_acc, bin_conf, bin_cnt = _bin_stats_maxprob(probs, true_one_hot, n_bins, adaptive_bins)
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
        save_dir = '/root/data1/xiugao4/ensembles_result_sheets'
        os.makedirs(save_dir, exist_ok=True)
        if seed is not None:
            save_path = os.path.join(save_dir, f'reliability_diagram_cdm_seed{seed}.png')
        else:
            save_path = os.path.join(save_dir, 'reliability_diagram_cdm.png')
    plt.savefig(save_path, dpi=300)
    if os.environ.get('DISPLAY', '') != '':
        plt.show()
    print(f'Reliability diagram saved to: {save_path}')

# ---------------- Temperature Scaling ---------------- #
def _softmax_np(logits: np.ndarray) -> np.ndarray:
    logits = logits - np.max(logits, axis=1, keepdims=True)
    expv = np.exp(logits)
    return expv / np.sum(expv, axis=1, keepdims=True)

def temperature_scale(probs: np.ndarray, true_one_hot: np.ndarray, max_iter: int = 200) -> (np.ndarray, float):
    # 使用对数概率近似为logits，优化单温度T以最小化NLL
    eps = 1e-12
    logits = np.log(np.clip(probs, eps, 1.0))
    labels = true_one_hot.argmax(axis=1)
    T = 1.0
    lr = 0.05
    for _ in range(max_iter):
        scaled = logits / T
        p = _softmax_np(scaled)
        # 负对数似然与其梯度（对T导数）
        # dNLL/dT = sum_i ( (p_i - y_i) * (-logits_i/T^2) )
        diff = p.copy()
        diff[np.arange(len(labels)), labels] -= 1.0
        grad = -np.sum(diff * (logits / (T * T)), axis=1).mean()
        T_new = max(1e-3, T - lr * grad)
        # 简单的学习率自适应
        if abs(T_new - T) < 1e-6:
            break
        T = T_new
    scaled_probs = _softmax_np(logits / T)
    return scaled_probs, float(T)

if __name__ == '__main__':
    # 机器学习ml和深度学习dl的各自10折准确率
    best_acc_ml = [0.8952,0.9179,0.9487,0.781,0.9897,0.8571,0.8154,0.8462,0.9692,0.8462]
    best_acc_dl = [0.9714,0.8974,0.9179,0.9429,0.8667,0.8476,0.7744,0.9385,0.8359,0.8256]

    # 随机种子设置
    seed = 42
    step = 70
    batch = 16

    # num_classes未被调用
    num_classes = 2
    classes = 2
    # vote——投票
    acc_vote = {}
    auc_vote = {}
    # all_probability未被调用
    all_probability = np.zeros([1, 2])

    # 调用get_y_label函数
    Label_all, group, id_num, label_num = get_y_label()
    n_splits = 10
    # 不动
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    # 折数计数器
    SKF = 1
    Label_true1 = np.zeros([1,2])  # 真实标签
    y_pred2 = np.zeros([1, 1])  # 逐步收集并存储每一折测试集的预测类别
    y_probs = np.zeros([1, 2])  # 逐步收集并存储每一折测试集的类别的预测概率

    # ================ Stage 1: 保存每折的预测结果 ================ #
    fold_predictions = {}  # 存储每折的预测概率
    fold_true_labels = {}  # 存储每折的真实标签

    for train_index, test_index in skf.split(Label_all, Label_all, group):
        print('------------------------------ skf = ', SKF, '------------------------------')
        # X: 这是数据矩阵或特征矩阵。split方法主要使用X来确定总样本数，并生成对应这些样本的索引。
        # 第一个Label_all实际上是所有的样本标签（一个一维数组）。对于StratifiedGroupKFold而言，它在 X 位置上需要一个能够表示所有样本的数据结构，以便确定总样本数（即len(X)）
        # 它的实际内容（标签值）对 StratifiedGroupKFold 划分索引的逻辑并无直接影响。
        y_train = Label_all[train_index]
        y_test = Label_all[test_index]
        id_num_train = id_num[train_index]  # 未被调用
        id_num_test = id_num[test_index]  # 未被调用
        label_num_train = label_num[train_index]  # 未被调用
        label_num_test = label_num[test_index]  # 未被调用
        labels = Label_all[test_index]  # 将测试集的真实标签提取出来，然后又之前的y_test重新赋值给labels

        # 仅仅初始化，不执行累加，如果要累加，得数组
        acc1 = -1
        sen1 = 0
        spe1 = 0

        # 读取数据并转化为numpy数组
        ml_data = pd.read_excel('/root/data1/xiugao4/'
                                 'mlp_probability_1080.xlsx', sheet_name=f'skf{SKF}', header=None)
        ml_data = np.array(ml_data)

        dl_data = pd.read_excel('/root/data1/xiugao4/'
                                 'ensembles_result_sheets/%d-%d-resnet-概率值.xlsx' % (step, seed), sheet_name=f'skf{SKF}', header=None)
        dl_data = np.array(dl_data)

        true_label1 = pd.read_excel(
            '/root/data1/xiugao4/ture_label_skf.xlsx',
            sheet_name=f'skf{SKF}', header=None)
        true_label1 = np.array(true_label1)

        # 将机器学习的分类输出概率由上述的数组转化为张量p1(模型1概率)
        p1 = torch.tensor(ml_data)  # 分类器1输出概率
        # 将深度学习的分类输出概率由上述的数组转化为张量p2(模型2概率)
        p2 = torch.tensor(dl_data)  # 分类器2输出概率

        # 代码从我们第一阶段准备的"历史成绩单"中，根据当前是第几折 (SKF-1)，精确地取出两个模型在这一折的历史准确率。这就是"自适应"的核心：权重是动态的，取决于模型在特定数据子集上的历史表现。
        accuracies = [best_acc_ml[SKF-1], best_acc_dl[SKF-1]]

        # 使用Deep Ensembles融合函数进行融合
        p_fuse, uncertainty = Deep_Ensembles_Fusion_adaptive([p1, p2], accuracies)

        # 将PyTorch Tensor转换为NumPy数组
        if isinstance(p_fuse, torch.Tensor):
            p_fuse = p_fuse.detach().cpu().numpy()
        if isinstance(uncertainty, torch.Tensor):
            uncertainty = uncertainty.detach().cpu().numpy()

        # 基于这个最终的、融合后的概率分布p_fuse，通过argmax选出概率最高的类别，作为本次融合的最终预测结果
        # 所以y_pred是一个具体的类别标签(0/1/2)，也就是说它是一个具体的数
        y_pred = np.argmax(p_fuse, axis=1)
        # 【修改】将真实标签也统一为 0 和 1 的格式
        true_label_zero_indexed = true_label1.flatten() - 1
        # 【修改】移除冗余的 if 结构，直接计算当前折的指标
        Matrix = confusion_matrix(true_label1, y_pred, labels=[0, 1])
        acc1 = cal_acc(Matrix)
        sen1, spe1 = cal_acc1(Matrix)

        print('best_acc:', acc1)
        print('best_sen & spe', sen1, spe1)
        # 【修改】累积总的预测结果，用于后续计算总混淆矩阵
        y_pred2 = np.vstack([y_pred2, y_pred.reshape([-1, 1])])
        y_probs = np.vstack([y_probs, p_fuse])

        # 【修改】将当前折的真实标签转换为 one-hot 格式
        true_label_one_hot = np.eye(classes)[true_label_zero_indexed]

        # ================ Stage 1: 保存每折的预测结果 ================ #
        # 将当前折的最佳预测结果保存到字典中
        fold_predictions[SKF] = p_fuse.copy()
        fold_true_labels[SKF] = true_label_one_hot.copy()

        # 计算的是当前折的AUC值(未像下面的最终结果一样，构建十折总的混淆矩阵)
        # true_label00为真实标签(期望为独热编码)，p_fuse1为预测概率，两者形状均为(n_samples, n_classes)
        auc_single(true_label_one_hot, p_fuse)

        SKF += 1

    # 【修改】不再从 excel 读取总标签，而是直接使用累积的真实标签
    true_label_df = pd.read_excel(
        '/root/data1/xiugao3/ture_label.xlsx',
        sheet_name='label', header=None)
    true_label_total_integer = np.array(true_label_df).flatten() - 1  # 统一为 0 和 1

    # 【修改】使用累积的预测标签和统一的真实标签构建总的混淆矩阵
    # 最终的真实标签和预测标签，构建总的混淆矩阵
    Matrix = confusion_matrix(true_label_total_integer, y_pred2[1:, :], labels=[0, 1])
    print('acc:', cal_acc(Matrix))
    # 【增加】在这里调用绘图，打印总混淆矩阵
    print("\n正在绘制10折交叉验证的【总混淆矩阵】（校准前）...")
    plot_confusion_matrix(Matrix)

    # 【修改】将总的真实标签转换为 one-hot 格式，用于后续评估
    true_label_total_one_hot = np.eye(classes)[true_label_total_integer]

    # 最终的真实标签(独热编码)和最终预测概率，计算总的AUC值
    # 计算总的AUC值
    auc_single(true_label_total_one_hot, y_probs[1:, :])
    # 【增加】在这里调用绘图，打印总 ROC 曲线
    print("正在绘制10折交叉验证的【总ROC曲线】（校准前）...")
    plot_roc_curve(true_label_total_one_hot, y_probs[1:, :], title='Total ROC Curve (Before Calibration)')

    # ================ 四阶段温度校准改进方案 ================ #
    # Stage 2: 评估未校准模型
    print("\n========== Stage 2: 评估未校准模型 ==========")

    probs_all = y_probs[1:, :]
    labels_one_hot = true_label_total_one_hot
    ece, mce, brier, _ = compute_calibration_metrics(probs_all, labels_one_hot, n_bins=15, adaptive_bins=True)

    print('未校准模型 -> ECE:', np.round(ece, 6), ' MCE:', np.round(mce, 6), ' Brier:', np.round(brier, 6))

    # 计算未校准模型的准确率和AUC
    uncalibrated_acc = cal_acc(Matrix)
    uncalibrated_auc = np.mean(auc_single(labels_one_hot, probs_all))
    print('未校准模型 -> ACC:', np.round(uncalibrated_acc, 4), ' AUC:', np.round(uncalibrated_auc, 4))

    save_dir = '/root/data1/xiugao4/ensembles_result_sheets'
    os.makedirs(save_dir, exist_ok=True)
    save_before = os.path.join(save_dir, f'reliability_diagram_cdm_deep_ensembles_before_ts_seed{seed}.png')
    plot_reliability_diagram(probs_all, labels_one_hot, n_bins=15, title='Reliability Diagram (CDM-Deep Ensembles, before TS)', save_path=save_before, adaptive_bins=True, show_counts=False, seed=seed)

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
    plot_confusion_matrix(calibrated_matrix)

    calibrated_auc = np.mean(auc_single(final_calibrated_labels, final_calibrated_probs))
    print("正在绘制校准后的【总ROC曲线】...")
    plot_roc_curve(final_calibrated_labels, final_calibrated_probs, title = 'Total ROC Curve (After Calibration)')
    print('校准后模型 -> ACC:', np.round(calibrated_acc, 4), ' AUC:', np.round(calibrated_auc, 4))

    # 绘制校准后的可靠性图
    save_after = os.path.join(save_dir, f'reliability_diagram_cdm_deep_ensembles_after_ts_seed{seed}.png')
    plot_reliability_diagram(
        final_calibrated_probs, final_calibrated_labels, n_bins=15,
        title='Reliability Diagram (CDM, after TS)',
        save_path=save_after,
        adaptive_bins=True, show_counts=False, seed=seed
    )

    # 打印校准温度统计
    temps = list(calibration_temperatures.values())
    print(f"\n校准温度统计: 平均={np.mean(temps):.6f}, 标准差={np.std(temps):.6f}")
    print(f"温度范围: [{np.min(temps):.6f}, {np.max(temps):.6f}]")

    # 对比结果
    print("\n========== 校准效果对比 ==========")
    print(f"ECE改善: {ece:.6f} -> {ece_cal:.6f} (改善: {ece - ece_cal:.6f})")
    print(f"MCE改善: {mce:.6f} -> {mce_cal:.6f} (改善: {mce - mce_cal:.6f})")
    print(f"Brier改善: {brier:.6f} -> {brier_cal:.6f} (改善: {brier - brier_cal:.6f})")
    print(f"准确率变化: {uncalibrated_acc:.4f} -> {calibrated_acc:.4f} (变化: {calibrated_acc - uncalibrated_acc:.4f})")
    print(f"AUC变化: {uncalibrated_auc:.4f} -> {calibrated_auc:.4f} (变化: {calibrated_auc - uncalibrated_auc:.4f})")



