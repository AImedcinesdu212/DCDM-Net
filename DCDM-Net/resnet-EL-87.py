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
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from net_last_muti import ResNet

# 获取分类标签、分组信息、ID、标签编号/顺序(用于构建文件路径)
def get_y_label():
    multi_class = pd.read_excel(r'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/原始数据/label.xlsx',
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
        label_num = np.array(self.label_num[index])
        # np.loadtxt()函数在构建文件路径时会用到这个label_num。无论是Python整数0还是0-维NumPy数组array(0)，它们都可以被 %d 格式化为字符串 "0"。
        data_read = np.loadtxt(r'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/dataset_timeseries3/ImageData%d.txt' % label_num,
                               delimiter=',')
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
        label = np.array(self.label[index])  # 获取当前样本的标签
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
        data_read = np.loadtxt(r'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/dataset_timeseries3/ImageData%d.txt' % label_num,
                               delimiter=',')
        data_read = data_read.reshape([54, 601])
        data_read1 = (data_read[0:18, :].reshape(1, 18, 601) - data_read_1_mean) / data_read_1_std
        data_read2 = (data_read[18:36, :].reshape(1, 18, 601) - data_read_2_mean) / data_read_2_std
        data_read3 = (data_read[36:54, :].reshape(1, 18, 601) - data_read_3_mean) / data_read_3_std
        data_read = np.hstack([data_read1.reshape(18, 601), data_read2.reshape(18, 601), data_read3.reshape(18, 601)])
        data_read = data_read.reshape([6, 3, 1803])
        data = torch.Tensor(data_read)
        label = np.array(self.label[index])
        label = torch.from_numpy(label)
        return data, label

"""
subDataset_train 和 subDataset_test 在代码结构上完全相同，但它们在实际运行时处理的数据和使用的归一化参数来源是不同的：
(1)它们分别处理训练集和测试集的样本。
(2)它们都使用当前交叉验证折的训练集计算出来的全局均值和标准差进行数据归一化。
"""

def plot_loss_acc_cure(epoch_list, loss_list, acc_list):
    plt.plot(epoch_list, loss_list)
    plt.plot(epoch_list, acc_list)
    plt.xlabel('Number of Epoch')
    plt.ylabel('loss and val_acc')
    plt.savefig('/home/jxy/PycharmProjects/jxy01/CSM+PD+HC数据/deep/loss_acc.png')
    plt.show()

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
    print("PPV:", np.round(PPV, 4), "mean:", np.round(np.mean(PPV), 4))
    print("NPV:", np.round(NPV, 4), "mean:", np.round(np.mean(NPV), 4))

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

    # 随机种子设置为87
    random_integer = 87
    setup_seed(random_integer)
    print('seed:', random_integer)
    # 实例化证据损失函数
    # 因为 num_classes 和 annealing_step 是这个损失函数对象最基本的、全局的配置参数。这些是整个生命周期中都不会改变的实例属性。
    # 一旦这些参数在 __init__ 中被存储为实例属性（例如 self.num_classes 和 self.annealing_step），那么这个实例的所有其他方法都可以通过 self. 前缀来访问它们。
    criterion = evidential_loss(num_classes=3, annealing_step=65)

    # 指定使用第一块GPU
    os.environ[
        "CUDA_VISIBLE_DEVICES"] = '0'
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:0"

    # 将损失函数移动到GPU上
    criterion = criterion.to(device)

    batch_size = 16
    num_classes = 3
    num_epoch = 100  # 每折交叉验证的训练轮数

    # 用于聚合交叉验证结果的变量
    final_matrix = 0  # 累积混淆矩阵
    final_acc = {}  # 存储每折的准确率
    final_auc = {}  # 存储每折的AUC
    final_confusion_matrix = {}  # 存储每折的混淆矩阵
    # final_labels 和 final_probability 用于累积所有折的真实标签和模型输出概率，以便计算全局AUC
    final_labels = np.zeros([1, 3])  # 累积所有测试样本的真实标签（one-hot）
    final_probability = np.zeros([1, 3])  # 累积所有测试样本的模型输出（证据转换为概率）

    Label_all, group, id_num, label_num = get_y_label()
    n_splits = 10
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    SKF = 1  # 当前交叉验证的折数计数器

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
        optimizer = optim.Adam(net.parameters(), lr=1e-3)  # 使用Adam优化器，学习率1e-3
        # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        # 学习率调度器：当验证指标（这里是验证准确率）在`patience`个epoch内没有改善时，学习率会乘以`factor`（即降低一半）。`mode='max'`表示希望指标最大化。
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=25,
                                                               threshold=1e-4, threshold_mode='abs', cooldown=0,
                                                               min_lr=1e-5, eps=1e-8)
        print('------------------------------ skf = ', SKF, '------------------------------')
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
                r'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/dataset_timeseries3/ImageData%d.txt' % label_num1,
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
        best_labels1 = np.zeros([1, 3])  # 临时变量，用于存储最佳epoch(达到最佳准确率)时的真实标签
        best_probability1 = np.zeros([1, 3])  # 临时变量，用于存储最佳epoch(达到最佳准确率)时的预测概率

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
                cnf_matrix = confusion_matrix(labels.cpu().numpy(), predicted.cpu().numpy(), labels=[0, 1, 2])
                MATRIX_train = MATRIX_train + np.array(cnf_matrix)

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
                    outputs, outputs1 = net(inputs)  # 前向传播

                    # 将真实标签转换为one-hot编码，用于AUC计算
                    one_hot = torch.zeros(len(y_test), num_classes).long()
                    labels1 = one_hot.scatter_(dim=1, index=labels.cpu().unsqueeze(dim=1),
                                               src=torch.ones(len(y_test), num_classes).long())

                    # 计算验证集损失
                    loss = criterion.get_evidence_loss(outputs.cpu(), labels.cpu(), epoch)
                    running_loss_val += loss.item()

                    # 计算当前批次的验证集混淆矩阵，并计算验证集准确率
                    _, predicted = torch.max(outputs1, 1)
                    cnf_matrix = confusion_matrix(labels.cpu().numpy(), predicted.cpu().numpy())
                    MATRIX = MATRIX + np.array(cnf_matrix)
                    acc_val[s] = cal_acc(MATRIX)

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

        # Loss1, Loss1_val, acc_val1, acc_train1 是在交叉验证 for 循环之前初始化的，并且只初始化一次，全部为零。(全局变量)
        # Loss, Loss_val, acc_train, acc_val 是在每一折交叉验证 `for每一折交叉验证 for 循环的内部被初始化的（作为空字典 {}）(局部变量)
        # Loss1 将存储所有10折的 epoch 级损失的总和。例如，Loss1[0] 是10次运行中第一个epoch损失的总和。
        # Loss (小写) 是当前折所有epoch的损失集合。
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

        # 累积当前折的最佳预测结果（标签和概率）
        best_labels1 = np.vstack([best_labels1, best_labels])
        final_labels = np.vstack([final_labels, best_labels])
        best_probability1 = np.vstack([best_probability1, best_probability])
        final_probability = np.vstack([final_probability, best_probability])

        # 存储当前折的最佳准确率、AUC和混淆矩阵
        final_acc[SKF] = best_acc
        final_auc[SKF] = np.round(np.mean(auc_single(best_labels, best_probability)), 4)
        final_confusion_matrix[SKF] = best_MATRIX

        # 保存当前折的最佳模型
        model_path = f'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/最新/决策融合/result-sheets/model_save/resnet-EL-87-fold{SKF}.pth'
        torch.save(best_model.state_dict(), model_path)

        SKF += 1  # 折数加1

    print('----------End----------')
    Epoch = np.reshape(Epoch, (1, num_epoch))
    plot_confusion_matrix(final_matrix)
    best_auc = auc_single(final_labels[1:, :], final_probability[1:, :])

    final_acc = final_acc.values()
    final_acc = list(final_acc)
    final_acc = np.array(final_acc)
    print('final_acc:', final_acc.tolist())
    final_auc = final_auc.values()
    final_auc = list(final_auc)
    final_auc = np.array(final_auc)
    print('final_auc:', final_auc.tolist())
    print('seed:', random_integer)



