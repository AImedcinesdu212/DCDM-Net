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
这份代码的核心目标是：将两个独立模型（一个机器学习模型，一个深度学习模型）的预测结果，通过基于概率不确定性的智能融合方式进行融合。它考虑模型预测的"概率分布"和"不确定性"，
评估每个模型对预测的"把握"，并根据它们的历史表现（准确率）和当前不确定性赋予不同的话语权，最终形成一个更稳健、更可靠的综合决策。

MC-Dropout版本：使用概率熵作为不确定性度量，结合历史准确率进行加权融合。
"""

'''原始不确定度量'''
# 调用部分被注释
# 这个函数实现的是一个原始的、基于纯粹证据理论的融合方法。您可以把它理解为一个“民主投票”的融合系统，它认为参与融合的两个模型是完全平等的，不偏袒任何一方。
def Uncertainty_aware_Fusion(alpha,classes,balance_term=False):
    """
    Uncertainty-aware Fusion (UF) to realize Collaborative Decision Making (CDM).
    """
    def Sub_UF(alpha1, alpha2):
        alpha = dict()
        alpha[0], alpha[1] = alpha1, alpha2
        b, S, E, u = dict(), dict(), dict(), dict()
        for v in range(2):
            S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
            E[v] = alpha[v] - 1
            b[v] = E[v] / (S[v].expand(E[v].shape))
            u[v] = classes / S[v]  # 因证据不足而保留的“不知道”部分
        bu0 = torch.mul(b[0], 1-u[0])
        bu1 = torch.mul(b[1], 1 - u[1])

        # 获取融合之后的b_f和u_f
        if balance_term:
            b_f = ((b[0] * 0.5 + b[1] * 0.5 + b[0] * b[1]) / 2 + bu0 + bu1)
            u_f = u[0] + u[1] + u[0] * u[1]
        # 默认采用else方法(False)
        else:
            # b[0] * b[1]：这是两个模型信念向量的逐元素相乘。这个项代表了**“共识的力量”**。如果两个模型都对同一个类别有较高的信念，那么相乘后的结果会显著放大这个共同的信念。如果它们意见不一，这一项就会很小。
            # + bu0 + bu1：bu0 和 bu1 是我们之前讨论过的“置信度加权的信念” (`b * (1-ub * (1-u))。加上这两项，代表了我们也要充分考虑每个模型独立的、经过自身信心调整后的意见。
            b_f = b[0] * b[1] + bu0 + bu1
            # 融合后的总不确定性，是两个模型各自不确定性的乘积
            # 这是一种非常乐观的融合方式。只有当两个模型都比较不确定时，u_f才会比较大。只要其中任何一个模型非常确定（比如u[0]接近0），融合后的总不确定性 `u_fu_f 就会被拉得非常低。这体现了一种“信任专家”的思想：只要有一个可靠的专家拍板，我们就整体上感到很确定
            u_f = u[0] * u[1]

        S_f = classes / u_f
        e_f = torch.mul(b_f, S_f.expand(b_f.shape))
        alpha_f = e_f + 1
        return alpha_f

    # 让这个融合函数变得可扩展，能够处理两个以上的多个模型（或多个信息源）的融合，而不是仅仅局限于两个
    # 假设输入的alpha是一个列表，包含了多个模型的Alpha参数向量。例如: alpha = [alpha_模型1, alpha_模型2, alpha_模型3]
    # 在循环开始前，它先创建了一个名为 alpha_fuse 的变量，并用第一个模型的Alpha向量 alpha[0] 来“占位”。
    # 但这个初始值在循环的第一次迭代中就会被立即覆盖。所以它在这里更像一个形式上的初始化，没有实际参与计算。
    alpha_fuse = alpha[0]  # 初始化
    # len(alpha)表示要融合的模型总数
    for v in range(len(alpha) - 1):
        # 处理第一次融合
        if v == 0:
            alpha_fuse = Sub_UF(alpha[0], alpha[1])
        # 处理后续的所有融合
        else:
            alpha_fuse = Sub_UF(alpha_fuse, alpha[v + 1])
    return alpha_fuse  # 返回最终融合结果


'''自适应加权融合：根据模型的性能或不确定性动态调整权重'''
# 这是整个代码的核心算法，负责将两个模型的预测结果根据其准确率进行加权融合。
# classes 就是指分类任务中的类别总数
def Uncertainty_aware_Fusion_adaptive(alpha, classes, accuracies):
    # def Sub_UF(...)是一个内部函数，专门处理两个模型 (alpha1, alpha2) 的融合
    def Sub_UF(alpha1, alpha2, weight1, weight2):
        # 将输入的两个alpha张量存入一个字典中
        alpha = dict()
        alpha[0], alpha[1] = alpha1, alpha2
        b, S, E, u = dict(), dict(), dict(), dict()

        # 2 代表要融合的模型的数量(v=1时处理第一个机器学习模型，v=2时处理第二个深度学习模型)
        for v in range(2):
            # 当 v = 0 时（处理第一个模型），S[0] = torch.sum(alpha[0], ...)表示计算第一个模型 (alpha[0] 也就是 alpha1) 的总证据量 S
            # S[v] = 狄利克雷分布的强度，代表总证据量(经过修正后的总证据量)。S是衡量模型整体信心的核心指标，与不确定性成反比
            # dim=1代表为类别维度。即S=sum(alpha_k)(k是类别)
            # alpha的含义就是修正后的证据
            S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
            # E[0]表示计算第一个模型(alpha[0]也就是alpha1)的证据E
            # E[v] = 证据 (Evidence)
            # 逆向操作，从Alpha参数中减去1，还原出模型最初收集到的原始证据E
            E[v] = alpha[v] - 1
            # b[0]表示计算第一个模型的信念b
            # b[v] = 信念 (Belief)，即证据在总证据量中的占比。它代表了模型在排除了不确定性后，如何分配其“有把握的”信心
            b[v] = E[v] / (S[v].expand(E[v].shape))
            # u[0]表示计算第一个模型的不确定性u
            # u[v] = 不确定性 (Uncertainty)，总证据量越大，不确定性越小
            # 总证据量S越大，不确定性u越小。u代表了模型因为证据不足而“不敢下判断”的部分，是民意调查中的“不知道”选项
            # classes 就是指分类任务中的类别总数
            u[v] = classes / S[v]

        # b[0]是之前计算出的第一个模型的信念(Belief)向量。您可以把它想象成模型对每个类别的“支持票数”的分布。
        # u[0]是第一个模型的不确定性(Uncertainty)。它是一个标量（一个数值），代表模型对当前这个样本预测的整体“犹豫程度”或“把握不足”。它的值在0到1之间，值越大，代表模型越不确定。
        # 1-u[0]就代表“确定性”或者说“总置信度”。它衡量了模型有多大的把握将信念分配给具体的类别，而不是归因于“未知”或“怀疑”。
        # torch.mul(...): 这是 PyTorch 中的逐元素乘法。它将信念向量 b[0] 中的每一个元素，都乘以总置信度 1 - u[0] 这个值。
        # bu0的整体含义是：用第一个模型的总置信度(1-u[0])，去调整它分配给每个类别的具体信念。
        # b[0] + u[0]不等于1，因为b[0]是一个向量，而u[0]是一个标量。信念向量b[0]的“各元素之和”加上不确定性标量u[0]等于1(即torch.sum(b[0]) + u[0] = 1)！！！
        # bu0 = torch.mul(b[0], 1 - u[0]) 的实际操作是：torch.mul([0.4, 0.2, 0.1], 0.7)
        # b[0] 和 1-u[0] 相乘，本质上是将模型的信念分布与其整体自信度进行耦合，得到一个经过自信度加权的信念向量。这个结果才能真正代表该模型在当前预测中的实际“贡献值”
        bu0 = torch.mul(b[0], 1 - u[0])
        # 第二个模型同理
        # 直接拿 b[0] 和 b[1] 去融合，就相当于，不管公司今年是赚了大钱还是亏了本，你都按照理想的100%奖金池去和别的部门争抢资源。这是不合理的。
        # 一个对自己判断只有30%把握的模型（u=0.7, 1-u=0.3），和一个有95%把握的模型（u=0.05, 1-u=0.95），它们提出的信念b的可信度是完全不同的。b * (1-u) 这个操作，就是在融合之前，先让每个模型根据自己的“底气”，主动地、公平地调整自己发言的音量。
        bu1 = torch.mul(b[1], 1 - u[1])


        # 加权信念和不确定性
        # 核心融合公式：加权融合两个模型的信念，并加上一个交互项
        # b_f = ...: 这是信念的融合。它不是简单地把两个模型的信念b相加或平均。而是根据外部传入的accuracies（即weight1, weight2）进行加权求和。这相当于一个专家委员会，历史业绩更好的专家（准确率更高的模型），他的“信念”b在最终决策中的分量更重。
        b_f = weight1 * b[0] + weight2 * b[1] + bu0 * bu1
        # b_f = weight1 * b[0] + weight2 * b[1] + b[0] * b[1]

        # 融合后的不确定性
        # 这是不确定性的融合。两者相乘意味着，只有当两个模型都非常确定（u都接近0）时，融合后的不确定性u_f才会很低。只要有一个模型表示“我没把握”（u较大），最终的综合判断就会保持谨慎，不确定性就不会太低。
        u_f = u[0] * u[1]

        # 在获得了融合后的信念b_f和不确定性u_f后，代码执行了一系列逆向计算。
        # 从融合后的不确定性 u_f 反推融合后的新总证据量S_f
        S_f = classes / u_f
        # 从融合后的信念b_f和新总证据量S_f，反推出融合后的新证据e_f
        e_f = torch.mul(b_f, S_f.expand(b_f.shape))
        # 这里省略了+1，可能是该融合算法变体的一种设定，直接将融合证据作为新的Alpha参数。最终，我们得到了一个全新的、代表了两个模型集体智慧的Alpha参数向量alpha_f
        alpha_f = e_f
        return alpha_f

    # 上述为方法的定义，下述为具体的传参过程！！！
    # 根据准确度计算每个模型的权重(从 accuracies 列表中获取两个模型的权重（即它们的历史准确率）)
    # 根据外部传入的accuracies（即weight1, weight2）进行加权求和。这相当于一个专家委员会，历史业绩更好的专家（准确率更高的模型），他的“信念”b在最终决策中的分量更重
    weight1 = accuracies[0]
    weight2 = accuracies[1]

    # 调用内部融合函数，传入两个模型的alpha参数和对应的权重
    alpha_fuse = Sub_UF(alpha[0], alpha[1], weight1, weight2)
    return alpha_fuse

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
    multi_class = pd.read_excel(r'/root/data1/xiugao3/label.xlsx',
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
    
    # 检查是否所有类别都存在
    class_counts = [np.sum(y_true[:, i]) for i in range(n_classes)]
    unique_classes = sum(1 for count in class_counts if count > 0)
    
    if unique_classes < 2:
        print(f"Warning: Only {unique_classes} class(es) present in this fold (likely due to group-based splitting), skipping AUC calculation")
        roc_auc = np.array([np.nan, np.nan])
        print("AUC: [nan nan] mean: nan")
        return roc_auc
    
    # 检查每个类别是否存在
    for i in range(n_classes):
        if np.sum(y_true[:, i]) == 0:
            # 如果该类别没有正样本，AUC无法计算
            print(f"Warning: No positive samples for class {i+1}, AUC set to 0.5")
            roc_auc[i] = 0.5
        elif np.sum(y_true[:, i]) == len(y_true):
            # 如果该类别全是正样本，AUC无法计算
            print(f"Warning: All samples are positive for class {i+1}, AUC set to 0.5")
            roc_auc[i] = 0.5
        else:
            try:
                fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_score[:, i])
                roc_auc[i] = auc(fpr[i], tpr[i])
            except ValueError as e:
                print(f"Warning: Error calculating AUC for class {i+1}: {e}, AUC set to 0.5")
                roc_auc[i] = 0.5
    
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
        save_dir = '/root/data1/xiugao3/mcd_result_sheets'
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

# --------- Probability fusion (MC-Dropout/standard probs) ---------
def weighted_average_probs(p1: torch.Tensor, p2: torch.Tensor, w1: float, w2: float) -> torch.Tensor:
    w_sum = max(1e-12, w1 + w2)
    return (w1 * p1 + w2 * p2) / w_sum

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
    
    # 检查数据分布
    print("Data distribution analysis:")
    print(f"Total samples: {len(Label_all)}")
    print(f"Class distribution: {np.bincount(Label_all)}")
    print(f"Unique groups: {len(np.unique(group))}")
    
    # 检查每个组的类别分布
    group_class_distribution = {}
    for g in np.unique(group):
        group_mask = group == g
        group_labels = Label_all[group_mask]
        unique_labels = np.unique(group_labels)
        group_class_distribution[g] = unique_labels
        print(f"Group {g}: classes {unique_labels}, samples {len(group_labels)}")
    
    # 检查是否有组只包含一个类别
    single_class_groups = [g for g, classes in group_class_distribution.items() if len(classes) == 1]
    if single_class_groups:
        print(f"Warning: {len(single_class_groups)} groups contain only one class: {single_class_groups}")
    else:
        print("All groups contain both classes")
    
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
        ml_data = pd.read_excel('/root/data1/xiugao3/'
                                 'mlp_probability_1080.xlsx', sheet_name=f'skf{SKF}', header=None)
        ml_data = np.array(ml_data)

        dl_data = pd.read_excel('/root/data1/xiugao3/'
                                 'mcd_result_sheets/%d-%d-resnet-概率值.xlsx' % (step, seed), sheet_name=f'skf{SKF}', header=None)
        dl_data = np.array(dl_data)

        true_label1 = pd.read_excel(
            '/root/data1/xiugao3/ture_label_skf.xlsx',
            sheet_name=f'skf{SKF}', header=None)
        true_label1 = np.array(true_label1)

        # 将机器学习的分类输出概率由上述的数组转化为张量p1(模型1概率)
        p1 = torch.tensor(ml_data)  # 分类器1输出概率
        # 将深度学习的分类输出概率由上述的数组转化为张量p2(模型2概率)
        p2 = torch.tensor(dl_data)  # 分类器2输出概率

        # MC-Dropout版本：使用基于概率不确定性的融合策略
        # 计算每个模型的不确定性（熵）作为融合权重
        entropy1 = -torch.sum(p1 * torch.log(p1 + 1e-10), dim=1, keepdim=True)
        entropy2 = -torch.sum(p2 * torch.log(p2 + 1e-10), dim=1, keepdim=True)
        
        # 不确定性越低，权重越高（1/entropy作为权重）
        # 同时考虑历史准确率
        acc1, acc2 = best_acc_ml[SKF-1], best_acc_dl[SKF-1]
        
        # 综合权重：准确率 × (1/不确定性)
        w1 = acc1 / (entropy1.mean() + 1e-10)
        w2 = acc2 / (entropy2.mean() + 1e-10)
        
        # 归一化权重
        w_sum = w1 + w2
        w1 = w1 / w_sum
        w2 = w2 / w_sum
        
        # 加权平均融合
        p_fuse = w1 * p1 + w2 * p2

        # 基于融合后的概率分布，先转为numpy再取argmax
        # 【修改】将预测类别统一为 0 和 1
        p_fuse_np = p_fuse.detach().cpu().numpy()
        y_pred = np.argmax(p_fuse_np, axis=1)
        # 【修改】将真实标签也统一为 0 和 1 的格式
        true_label_zero_indexed = true_label1.flatten() - 1
        # 【修改】移除冗余的 if 结构，直接计算当前折的指标
        Matrix = confusion_matrix(true_label_zero_indexed, y_pred, labels=[0, 1])
        acc1 = cal_acc(Matrix)
        sen1, spe1 = cal_acc1(Matrix)

        print('best_acc:', acc1)
        print('best_sen & spe', sen1, spe1)
        # 【修改】累积总的预测结果，用于后续计算总混淆矩阵
        y_pred2 = np.vstack([y_pred2, y_pred.reshape([-1, 1])])
        y_probs = np.vstack([y_probs, p_fuse_np])

        # 【修改】将当前折的真实标签转换为 one-hot 格式
        true_label_one_hot = np.eye(classes)[true_label_zero_indexed]

        # ================ Stage 1: 保存每折的预测结果 ================ #
        # 将当前折的最佳预测结果保存到字典中
        # 【修改】将 one-hot 格式的真实标签保存到字典中，这是修正校准错误的关键
        fold_predictions[SKF] = p_fuse_np.copy()
        fold_true_labels[SKF] = true_label_one_hot.copy()

        # 添加调试信息：显示当前折的类别分布
        print(f"Fold {SKF} class distribution:")
        print(f"  Class 1 samples: {np.sum(true_label_one_hot[:, 0])}")
        print(f"  Class 2 samples: {np.sum(true_label_one_hot[:, 1])}")
        print(f"  Total samples: {len(true_label_one_hot)}")
        
        # 计算的是当前折的AUC值(未像下面的最终结果一样，构建十折总的混淆矩阵)
        # true_label00为真实标签(期望为独热编码)，p_fuse1为预测概率，两者形状均为(n_samples, n_classes)
        auc_single(true_label_one_hot, p_fuse_np)

        SKF += 1

    # 【修改】不再从 excel 读取总标签，而是直接使用累积的真实标签
    true_label_df = pd.read_excel(
        '/root/data1/xiugao3/ture_label.xlsx',
        sheet_name='label', header=None)
    true_label_total_integer = np.array(true_label_df).flatten() - 1 # 统一为 0 和 1

    # 最终的真实标签和预测标签，构建总的混淆矩阵
    # 【修改】使用累积的预测标签和统一的真实标签构建总的混淆矩阵
    Matrix = confusion_matrix(true_label_total_integer, y_pred2[1:, :], labels=[0, 1])
    print('acc:', cal_acc(Matrix))
    # 【增加】在这里调用绘图，打印总混淆矩阵
    print("\n正在绘制10折交叉验证的【总混淆矩阵】（校准前）...")
    plot_confusion_matrix(Matrix)

    # 【修改】将总的真实标签转换为 one-hot 格式，用于后续评估
    true_label_total_one_hot = np.eye(classes)[true_label_total_integer]
    # 计算总的AUC值
    # 最终的真实标签(独热编码)和最终预测概率，计算总的AUC值
    auc_single(true_label_total_one_hot, y_probs[1:, :])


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

    save_dir = '/root/data1/xiugao3/mcd_result_sheets'
    os.makedirs(save_dir, exist_ok=True)
    save_before = os.path.join(save_dir, f'reliability_diagram_cdm_before_ts_seed{seed}.png')
    plot_reliability_diagram(probs_all, labels_one_hot, n_bins=15, title='Reliability Diagram (CDM, before TS)', save_path=save_before, adaptive_bins=True, show_counts=False, seed=seed)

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
    save_after = os.path.join(save_dir, f'reliability_diagram_cdm_after_ts_seed{seed}.png')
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



