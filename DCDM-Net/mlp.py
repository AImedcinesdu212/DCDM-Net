"""
在最佳配置下(最佳特征数量和最佳模型超参数)，我们最终得到的模型表现究竟如何？
"""
import torch
from matplotlib import pyplot as plt
from openpyxl.reader.excel import load_workbook
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.decomposition import PCA
from sklearn.decomposition import KernelPCA
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc
import numpy as np
import pandas as pd
import time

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
    # 增加了打印每个类别AUC和平均AUC的逻辑
    print("AUC:", np.round(roc_auc, 4), "mean:", np.round(np.mean(roc_auc), 4))
    return roc_auc

# 与第二阶段的代码完全相同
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
# 接收一个混淆矩阵，计算并打印详细的分类评估指标（ACC, SEN/TPR, Pre/PPV），然后绘制并显示该混淆矩阵的图形。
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
    print("Pre:", np.round(PPV, 4), "mean:", np.round(np.mean(PPV), 4))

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

if __name__ == '__main__':
    start = time.time()
    print("start searching at ", time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start)))

    # 与第二阶段相同
    data = pd.read_excel(r'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/feature_3kinds.xlsx',
                         sheet_name='label', header=0, skiprows=0)
    X = pd.read_excel(r'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/MLP_shap_value1.xlsx',
                      sheet_name='Sheet1', header=0)

    # 将经过SHAP分析并可能按照重要性排序的数据提取出来
    # 此处不应该是选择已经筛选好的特征数量ii1吗？
    X = X.iloc[:665, 0:1080]
    y = data.iloc[:, 0]
    group = data.iloc[:, 1]
    group = np.array(group)
    scaler = MinMaxScaler()
    skf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    MATRIX = 0
    # 或者可以写为final_acc=dict()，创建空字典的另一种方式
    final_acc = {}
    final_auc = {}
    final_labels = np.zeros([1, 1])
    # 累积（垂直堆叠）所有测试折叠的真实标签y_test
    y_test1 = np.zeros([1, 1])
    final_probability = np.zeros([1, 3])
    # 累积所有测试折叠的真实标签，但这些标签是经过One-Hot编码的
    y_true_00 = np.zeros([1, 3])
    # load_workbook('/path/to/your/file.xlsx'): 这个函数的作用是加载（打开）一个已经存在的Excel工作簿文件(最开始里面内容是空的)。
    # 加载后的工作簿对象被赋值给变量wb
    # 准备一个Excel文件，以便在循环中记录和保存模型的详细输出（预测概率）
    wb = load_workbook(
        '/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/最新/决策融合/result-sheets/两种数据/ML/mlp-概率值-1080.xlsx')
    # SKF作为计数器，用于进入下一阶段的折叠fold
    SKF = 0
    # Excel文件的工作簿sheet_name，skf{Skf},例如skf1, skf2, ..., skf10
    Skf = 1
    for train_index, test_index in skf.split(X, y, group):
        # train_index和test_index都是一维数组，形状为(N,)。
        # 这些整数N代表了原始数据集X(或y, group)中样本的行索引

        # X是一个DataFrame，形状是 (总样本数, 特征数)，即(665, 1080)。
        # train_index包含训练集样本的行索引。len(train_index)决定了X_train1的行数。
        # X_train1 选择了X的所有列。
        # 所以，X_train1的shape将是(len(train_index), X.shape[1]),例如(598, 1080)，是二维的Pandas DataFrame

        # X_test1的shape 将是 (len(test_index), X.shape[1])，例如(67, 1080)，是二维的Pandas DataFrame

        # y是一个Pandas Series（因为代码y=data.iloc[:, 0]通常会得到 Series），形状是(总样本数,)，即(665,)。
        # train_index包含了训练集样本的行索引
        # y_train的shape将是(len(train_index),)，例如(598,)，是一维的Pandas DataFrame

        # y_test的shape将是(len(test_index),)，例如(67,)，是一维的Pandas DataFrame
        X_train1 = X.iloc[train_index]
        X_test1 = X.iloc[test_index]
        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        # 将一维的Pandas DataFrame格式的y_test转化为一维数组y_test0
        y_test0 = np.array(y_test)
        # 只有数组才有reshape属性。将一维数组扩充为二维数组
        y_test0 = y_test0.reshape([len(y_test0), 1])
        # y_test1作为初始化必须要有(当在一个循环中逐步收集数据并将其堆叠成一个大的NumPy数组时，需要一个初始数组作为起点。如果y_test1是空的，np.vstack()就无法工作（因为它需要至少两个数组来堆叠）)
        # y_test1的思想(先占位，后切除)
        y_test1 = np.vstack([y_test1, y_test0])  # 累积原始的真实标签 (数字0, 1, 2)

        scaler.fit(X_train1)
        # 此时经过transform后的X_train、X_test均已由二维的PdSeries变成二维数组了
        X_train = scaler.transform(X_train1)
        X_test = scaler.transform(X_test1)

        # 这两个值正是第一阶段找到的“最佳”超参数组合，也是第二阶段网格搜索中会测试的值。这意味着这个第三阶段是在使用第二阶段找到（或确认）的最优超参数。
        model = MLPClassifier(hidden_layer_sizes=(80,),
                              activation='relu',
                              solver='adam',
                              max_iter=500,
                              random_state=42)
        model.fit(X_train, y_train)
        y_true1 = (np.mat(y_test)).A
        y_true = y_true1.ravel()
        y_true1 = y_true.tolist()
        # 进行独热编码前先转化为列表
        for j in range(len(y_true1)):
            if y_true1[j] == 0:
                y_true1[j] = [1, 0, 0]
            if y_true1[j] == 1:
                y_true1[j] = [0, 1, 0]
            if y_true1[j] == 2:
                y_true1[j] = [0, 0, 1]
        y_true1 = np.array(y_true1)

        y_prediction = model.predict(X_test)
        y_prediction = np.array(y_prediction)
        # 将(n_test_samples,)的一维数组y_prediction重塑为(n_test_samples,1)的二维数组
        y_prediction = y_prediction.reshape([len(y_prediction), 1])

        # y_score为(n_test_samples, n_classes) 的二维NumPy数组
        y_score = model.predict_proba(X_test)
        y_score = np.array(y_score)
        # 从严格的矩阵运算角度看，(N,) 和 (N, 1) 是不同的，但在许多NumPy和SciPy函数中（包括Scikit-learn），对这种仅在维度上增加了一个大小为1的维度的情况，通常会进行隐式处理（或称为广播兼容性）。
        # 当 confusion_matrix 接收到 (N,) 和 (N, 1) 形状的输入时，它会将 (N, 1) 数组视为等同于 (N,) 数组，因为它们本质上都代表了 N 个独立的样本值。对于这类统计和指标计算函数，其内部逻辑通常关注的是元素本身，而不是其在数组中的严格二维布局
        cnf_matrix = confusion_matrix(y_true, y_prediction)

        MATRIX = MATRIX + cnf_matrix
        final_acc[SKF] = cal_acc(cnf_matrix)
        final_auc[SKF] = np.round(np.mean(auc_single(y_true1, y_score)), 4)
        SKF += 1

        # 这些累积数据在后续用于计算整体的性能指标，特别是对于整体ROC曲线和AUC。
        final_labels = np.vstack([final_labels, y_prediction])
        final_probability = np.vstack([final_probability, y_score])
        y_true_00 = np.vstack([y_true_00, y_true1])  # 累积One-Hot格式的真实标签

        sheet_name = f'skf{Skf}'
        ws = wb.create_sheet(title=sheet_name)
        # y_score 是一个二维NumPy数组。tolist()方法会将其转换为一个标准的Python 嵌套列表 (list of lists)。
        # 如果y_score是np.array([[0.1, 0.8, 0.1], [0.7, 0.2, 0.1]])，那么y_score.tolist() 将是 [[0.1, 0.8, 0.1], [0.7, 0.2, 0.1]]
        # for row in ...会遍历 y_score.tolist() 这个嵌套列表中的每一个子列表。在每次循环迭代中，row 变量会依次取到 y_score.tolist() 中的一个子列表，这个子列表就代表了一个测试样本的预测概率
        for row in y_score.tolist():
            ws.append(row)
        wb.save(
            '/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/最新/决策融合/result-sheets/两种数据/ML/mlp-概率值-1080.xlsx')
        Skf += 1
    # 等把所有10折的数据都存储进来之后，再移除初始的零行
    final_labels1 = final_labels[1:, :]
    final_probability1 = final_probability[1:, :]
    y_true_001 = y_true_00[1:, :]

    # 利用累积了10折的数据来计算下列指标
    # 打印总混淆矩阵 (MATRIX)：这是所有10折测试集混淆矩阵的总和，代表了模型在整个数据集上的整体表现。
    print('Matrix:')
    print(MATRIX)
    # print('ACC:', np.round(acc, 5), 'mean:', np.mean(acc))
    final_acc = final_acc.values()
    final_acc = list(final_acc)
    final_acc = np.array(final_acc)

    # 打印整体ACC: cal_acc(MATRIX) 基于累积的总混淆矩阵计算平均准确率。
    print('acc:', cal_acc(MATRIX))
    plot_confusion_matrix(MATRIX)
    # 打印每折的ACC列表 (final_acc)
    print('final_acc:', final_acc.tolist())

    # 打印整体AUC: auc_single(y_true_001, final_probability1) 计算并打印基于所有测试样本累积的预测概率和真实标签的整体AUC值（每个类别和平均值）。
    final_auc = final_auc.values()
    final_auc = list(final_auc)
    final_auc = np.array(final_auc)
    print('auc:', auc_single(y_true_001, final_probability1))
    # 打印每折的AUC列表 (final_auc)
    print('final_auc:', final_auc.tolist())

    # wb1 = load_workbook('/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/最新/决策融合/result-sheets/两种数据/ML/mlp-all.xlsx')
    # sheet_name = 'all'
    # ws1 = wb1.create_sheet(title=sheet_name)
    # for row in final_probability1.tolist():
    #     ws1.append(row)
    # wb1.save('/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/最新/决策融合/result-sheets/两种数据/ML/mlp-all.xlsx')

    # 记录程序运行的总时间
    end = time.time()
    print("finish searching at ", time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end)))
    print("time-expense:", (end - start) / 60, "minutes")