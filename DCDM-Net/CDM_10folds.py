import pandas as pd
import torch
import torch.nn.functional as F
import numpy as np
from matplotlib import pyplot as plt
from openpyxl.reader.excel import load_workbook
from sklearn.metrics import confusion_matrix, roc_curve, auc
import torch.distributions as distributions
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

"""
这份代码的核心目标是：将两个独立模型（一个机器学习模型，一个深度学习模型）的预测结果，通过一种远比简单投票或平均更智能的方式进行融合。它不只看模型预测的“概率”，
而是深入到模型预测的“证据”层面，评估每个模型对预测的“把握”，并根据它们过往的表现（准确率）赋予不同的话语权，最终形成一个更稳健、更可靠的综合决策。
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
    multi_class = pd.read_excel(r'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/原始数据/label.xlsx',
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
    classes = ['HCs', 'CSM', 'PD']
    classNumber = 3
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
    n_classes = 3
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


if __name__ == '__main__':
    # 机器学习ml和深度学习dl的各自10折准确率
    best_acc_ml = [0.8952,0.9179,0.9487,0.781,0.9897,0.8571,0.8154,0.8462,0.9692,0.8462]
    best_acc_dl = [0.9714,0.8974,0.9179,0.9429,0.8667,0.8476,0.7744,0.9385,0.8359,0.8256]

    # 改
    seed = 42
    step = 50
    batch = 16

    # num_classes未被调用
    num_classes = 3
    classes = 3
    # vote——投票
    acc_vote = {}
    auc_vote = {}
    # all_probability未被调用
    all_probability = np.zeros([1, 3])

    # 调用get_y_label函数
    Label_all, group, id_num, label_num = get_y_label()
    n_splits = 10
    # 不动
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    # 折数计数器
    SKF = 1
    Label_true1 = np.zeros([1,3])  # 真实标签
    y_pred2 = np.zeros([1, 1])  # 逐步收集并存储每一折测试集的预测类别
    y_probs = np.zeros([1, 3])  # 逐步收集并存储每一折测试集的类别的预测概率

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
        acc1 = 0
        sen1 = 0
        spe1 = 0

        # 读取数据并转化为numpy数组
        ml_data = pd.read_excel('/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/最新/决策融合/'
                                 'result-sheets/两种数据/ML/mlp-概率值.xlsx', sheet_name=f'skf{SKF}', header=None)
        ml_data = np.array(ml_data)

        dl_data = pd.read_excel('/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/最新/决策融合/'
                                 'result-sheets/两种数据/EL/step/%d-%d-resnet-概率值.xlsx' % (step, seed), sheet_name=f'skf{SKF}', header=None)
        dl_data = np.array(dl_data)

        true_label1 = pd.read_excel(
            '/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/最新/决策融合/result-sheets/两种数据/ture_label_skf.xlsx',
            sheet_name=f'SKF{SKF}', header=None)
        true_label1 = np.array(true_label1)

        # 将机器学习的分类输出概率由上述的数组转化为张量p1(模型1证据)
        p1 = torch.tensor(ml_data)  # 分类器1输出概率
        # 将深度学习的分类输出概率由上述的数组转化为张量p2(模型2证据)
        p2 = torch.tensor(dl_data)  # 分类器2输出概率

        alpha1 = softmax_to_dirichlet(p1).concentration
        alpha2 = softmax_to_dirichlet(p2).concentration

        # 代码从我们第一阶段准备的“历史成绩单”中，根据当前是第几折 (SKF-1)，精确地取出两个模型在这一折的历史准确率。这就是“自适应”的核心：权重是动态的，取决于模型在特定数据子集上的历史表现。
        accuracies = [best_acc_ml[SKF-1], best_acc_dl[SKF-1]]

        # uncertainty_ml = compute_uncertainty(p1)
        # uncertainty_dl = compute_uncertainty(p2)
        # uncertainties = [uncertainty_ml, uncertainty_dl]

        # 使用不确定性感知融合函数进行融合
        # alpha_fuse = Uncertainty_aware_Fusion([alpha1, alpha2], classes, balance_term=False)  ##(c:534, tau:967)
        alpha_fuse = Uncertainty_aware_Fusion_adaptive([alpha1, alpha2], classes, accuracies)  ##(c:867, tau:967)


        # 将融合后的 alpha_fuse 转换为最终概率分布
        # 概率分布可通过 alpha_fuse_i / sum(alpha_fuse, dim=1) 获得期望(均值)概率
        p_fuse = alpha_fuse / alpha_fuse.sum(dim=1, keepdim=True)

        # 基于这个最终的、融合后的概率分布p_fuse，通过argmax选出概率最高的类别，作为本次融合的最终预测结果
        # 所以y_pred是一个具体的类别标签(0/1/2)，也就是说它是一个具体的数
        y_pred = np.argmax(p_fuse, axis=1)
        Matrix = confusion_matrix(true_label1, y_pred)
        if cal_acc(Matrix) > acc1:
            acc1 = cal_acc(Matrix)
            sen1, spe1 = cal_acc1(Matrix)
            # 这里每存储完一个暂优值，就会在下面拼接到初始化数组中
            y_pred1 = y_pred  # 标量单值(一维)
            p_fuse1 = p_fuse  # 二维(1,3)
            true_label00 = true_label1

        print('best_acc:', acc1)
        print('best_sen & spe', sen1, spe1)
        # 将y_pred1由原来的一维重塑为2维，拼接在初始化数组y_pred2的后面
        y_pred2 = np.vstack([y_pred2, y_pred1.reshape([len(y_pred1), 1])])
        # p_fuse1本身就是形状(1,3)，所以不用重塑，直接拼接
        y_probs = np.vstack([y_probs, p_fuse1])

        true_label00 = (np.mat(true_label00)).A
        true_label00 = true_label00.ravel()
        true_label00 = true_label00.tolist()
        for j in range(len(true_label00)):
            if true_label00[j] == 0:
                true_label00[j] = [1, 0, 0]
            if true_label00[j] == 1:
                true_label00[j] = [0, 1, 0]
            if true_label00[j] == 2:
                true_label00[j] = [0, 0, 1]
        true_label00 = np.array(true_label00)
        # 计算的是当前折的AUC值(未像下面的最终结果一样，构建每折的混淆矩阵)
        # true_label00为真实标签(期望为独热编码)，p_fuse1为预测概率，两者形状均为(n_samples, n_classes)
        auc_single(true_label00, p_fuse1)

        SKF += 1

    true_label = pd.read_excel(
        '/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/最新/决策融合/result-sheets/两种数据/ture_label.xlsx',
        sheet_name='label', header=None)
    true_label = np.array(true_label)
    print(true_label.shape, y_pred2.shape)
    # 最终的真实标签和预测标签，构建总的混淆矩阵
    Matrix = confusion_matrix(true_label, y_pred2[1:, :])
    print('acc:', cal_acc(Matrix))
    plot_confusion_matrix(Matrix)

    true_label = (np.mat(true_label)).A
    true_label = true_label.ravel()
    true_label = true_label.tolist()
    for j in range(len(true_label)):
        if true_label[j] == 0:
            true_label[j] = [1, 0, 0]
        if true_label[j] == 1:
            true_label[j] = [0, 1, 0]
        if true_label[j] == 2:
            true_label[j] = [0, 0, 1]
    true_label = np.array(true_label)
    # 最终的真实标签(独热编码)和最终预测概率，计算总的AUC值
    auc_single(true_label, y_probs[1:, :])



