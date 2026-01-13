"""
mlp_1080.py 承上启下，它回答了这样一个问题：“我们应该用前多少个重要特征，并如何配置模型，才能达到最佳效果？
"""
import torch
# openpyxl 是为了读取和写入Excel文件。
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


"""
基于第一阶段SHAP分析的结果，进行特征选择，以期找到一个更精简、性能可能更好的特征子集来训练MLP模型。
同时，它也更详细地记录和评估模型在交叉验证中的表现。
"""
# y_true: 真实标签，期望是One-Hot编码格式的数组。例如，对于3分类，一个样本的真实类别如果是0，则[1, 0, 0]。形状应为(n_samples, n_classes)。
# y_score: 模型预测的概率，即 model.predict_proba() 的输出。形状也应为 (n_samples, n_classes)。
# 作用：计算每个类别的AUC值。这个函数依赖于 y_true 已经被转换为 One-Hot 编码格式（为了形状相符合）。
def auc_single(y_true, y_score):
    n_classes = 3
    fpr = dict()
    tpr = dict()
    # 键为类别标签(0,1,2)，值为计算出的每个类别的AUC值（标量，具体的浮点数）
    roc_auc = dict()
    for i in range(n_classes):
        # 为当前类别i计算ROC曲线所需的FPR（假正例率）、TPR（真正例率）和阈值。
        # y_true[:, i] 提取的是真实标签中当前类别的列（1表示是该类别，0表示不是）。(提取的是当前类别列的样本数量)
        # y_score[:, i] 提取的是模型预测概率中当前类别的列。(提取的是当前类别列的样本数量)
        # 提取的都是同样的数量(都是i)
        fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_score[:, i])
        # 根据计算出的FPR和TPR，计算当前类别 i 的AUC值。
        roc_auc[i] = auc(fpr[i], tpr[i])
    roc_auc = list(roc_auc.values())
    roc_auc = np.array(roc_auc)
    # 这个NumPy数组的形状是 (3,)，即一个一维数组，包含3个元素。
    return roc_auc


# 计算并返回平均类别准确率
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
    # 对这些每个类别的准确率求平均，并四舍五入到4位小数。
    mean_acc = np.round(np.mean(ACC), 4)
    # 返回的是平均类别准确率
    return mean_acc

if __name__ == '__main__':
    start = time.time()
    print("start searching at ", time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start)))

    # 依旧读取标签和分组信息
    data = pd.read_excel(r'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/feature_3kinds.xlsx',
                         sheet_name='label', header=0, skiprows=0)
    # 数据来源改变(原始特征数据→排序后的特征数据)
    X = pd.read_excel(r'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/MLP_shap_value1.xlsx',
                      sheet_name='Sheet1', header=0)
    # 获得标签信息
    y = data.iloc[:, 0]
    # 获得分组信息
    group = data.iloc[:, 1]
    group = np.array(group)
    # 实例化标准化器
    scaler = MinMaxScaler()
    # 设置随机种子为42
    random_state = 42
    print('random_state:', random_state)
    skf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=random_state)
    AUC1 = 0
    # 用于累积每个类别的准确率
    acc1 = [0, 0, 0]
    # 用于累积每个类别的AUC值
    auc_four1 = [0, 0, 0]
    # 用于存储最终的最优超参数组合情况下的10折交叉验证结果所计算出的score(赋值给best_score)(score=类别的平均准确率)
    # 而final_acc仅仅存储的是中间过程中迭代超参数组合的10折交叉验证结束后，final_acc存储的是10个这样的键值对。
    best_score = 0
    MATRIX = 0

    # 或者可以写为final_acc=dict()，创建空字典的另一种方式
    final_acc = {}  # 字典，用于存储每个折叠(SKF)的准确率
    final_labels = np.zeros([1, 1])  # 用于累积所有折叠的真实标签(二维数组，一行一列)
    final_probability = np.zeros([1, 3])  # 用于累积所有折叠的预测概率(二维数组，一行三列)


    """
    第一阶段的SHAP保存逻辑是为了将特征按照重要性（比如，平均绝对SHAP值）从高到低排列，那么这个第二阶段通过 X.iloc[:, 0:ii] 来截取“前 ii 个特征”的做法就非常合理。
    它是在尝试找到一个最佳的特征数量，通过逐步减少最不重要的特征（根据SHAP值排序）。
    """
    # 这个循环的目的是从267个特征开始，逐步减少特征数量，直到只使用1个特征，每次减少一个特征来评估模型性能。
    for ii in np.arange(267, 0, -1):
        print('-------------------------number of features:', ii, '-------------------------------')
        # 在每次迭代中，都从原始X中选取前ii列（即ii个特征）作为当前的特征集。这隐含地假设了MLP_shap_value1.xlsx中的特征是按照重要性（例如，SHAP值）从左到右排序的。
        X = X.iloc[:, 0:ii]  # 每次迭代都截取前ii个特征
        # 中层循环：隐藏层大小 (50, 60, 70, 80, 90)
        for hidden_layer_sizes in np.arange(50, 100, 10):
            # 内层循环：最大迭代次数 (500)
            for max_iter in np.arange(500, 600, 100):
                SKF = 0  # 每次新的参数组合，重置SKF计数
                Skf = 1  # 变量Skf似乎没有被使用
                for train_index, test_index in skf.split(X, y, group):
                    X_train1 = X.iloc[train_index]
                    X_test1 = X.iloc[test_index]
                    y_train = y.iloc[train_index]
                    y_test = y.iloc[test_index]  # y_test是一个Pandas Series(y就是一个Pandas Series)，是一个一维数据结构。
                    scaler.fit(X_train1)
                    X_train = scaler.transform(X_train1)
                    # scaler.transform()方法通常接受一个DataFrame或NumPy数组，并返回一个NumPy数组。所以，X_test 是一个形状为 (n_test_samples, ii) 的NumPy数组。
                    X_test = scaler.transform(X_test1)

                    model = MLPClassifier(hidden_layer_sizes=(hidden_layer_sizes,),  # 隐藏层大小
                                          activation='relu',  # 激活函数
                                          solver='adam',  # 优化算法
                                          max_iter=max_iter,  # 最大迭代次数
                                          random_state=42)
                    model.fit(X_train, y_train)
                    # 当用np.mat()转换一个一维数组或 Series 时，它会将其解释为列向量。
                    # np.mat(y_test) 会将一维的 Pandas Series 转换为一个 (n_test_samples, 1) 的NumPy矩阵。
                    # .A属性将这个NumPy矩阵转换为NumPy数组，结果仍然是 (n_test_samples, 1) 的二维数组。
                    y_true1 = (np.mat(y_test)).A
                    # 展平后的y_true的形状是(n_test_samples,)，是一个一维数组。这个y_true才是用于confusion_matrix的真实标签。
                    y_true = y_true1.ravel()
                    # 将 y_true (一维NumPy数组) 转换为 Python 列表。
                    y_true1 = y_true.tolist()
                    # 转换为 One-Hot 编码的循环
                    # 这个循环将 y_true1 列表中的每个整数标签（0, 1, 2）替换为一个 One-Hot 编码的列表（例如 [1, 0, 0]）。
                    for j in range(len(y_true1)):
                        if y_true1[j] == 0:
                            y_true1[j] = [1, 0, 0]
                        if y_true1[j] == 1:
                            y_true1[j] = [0, 1, 0]
                        if y_true1[j] == 2:
                            y_true1[j] = [0, 0, 1]
                    # y_true1在未转化为数组前，是一个列表的列表(本身就是一个列表，对列表中的元素又转化为列表)，形状为(n_test_samples, 3)
                    # 最终得到形状为(n_test_samples, 3)的二维数组
                    y_true1 = np.array(y_true1)

                    # scaler.transform() 方法通常接受一个DataFrame或NumPy数组，并返回一个NumPy数组。所以，X_test 是一个形状为 (n_test_samples, ii) 的NumPy数组。
                    # y_prediction是 (n_test_samples,)，是一个一维数组，其中每个元素是对应样本的预测类别
                    # model.predict()返回的通常也是一个Numpy数组。
                    y_prediction = model.predict(X_test)
                    y_prediction = np.array(y_prediction)
                    # len(y_prediction)即为n_test_samples。
                    # 重塑为一个形状为 (n_test_samples, 1) 的二维数组。
                    y_prediction = y_prediction.reshape([len(y_prediction), 1])

                    # y_score为(n_test_samples, n_classes) 的二维NumPy数组
                    y_score = model.predict_proba(X_test)
                    y_score = np.array(y_score)
                    cnf_matrix = confusion_matrix(y_true, y_prediction)
                    FP = cnf_matrix.sum(axis=0) - np.diag(cnf_matrix)
                    FN = cnf_matrix.sum(axis=1) - np.diag(cnf_matrix)
                    TP = np.diag(cnf_matrix)
                    TN = cnf_matrix.sum() - (FP + FN + TP)
                    FP = FP.astype(float)
                    FN = FN.astype(float)
                    TP = TP.astype(float)
                    TN = TN.astype(float)

                    # 计算每个类别的准确率
                    ACC = (TP + TN) / (TP + FP + FN + TN)
                    for i in range(len(ACC)):
                        if 0 <= ACC[i] <= 10:
                            ACC[i] = ACC[i]
                        else:
                            ACC[i] = float(0)
                    matrix = np.array(cnf_matrix)
                    # 调用自定义函数计算每个类别的AUC值(因为返回值是一个(3,)的数组)
                    # 作为NumPy数组的AUC可以和作为Python列表的auc_four1执行相加操作。NumPy的广播机制会隐式地将列表auc_four1转换为NumPy数组。
                    AUC = auc_single(y_true1, y_score)

                    acc1 = acc1 + ACC
                    auc_four1 = auc_four1 + AUC
                    MATRIX = MATRIX + cnf_matrix
                    # 将当前折叠的平均类别准确率存储在final_acc字典中(键为SKF，值为当前SKF的平均类别准确率(1个数))。SKF是一个计数器，从0到9。
                    # 某个超参数组合的10折交叉验证结束后，final_acc存储的是10个这样的键值对。
                    final_acc[SKF] = cal_acc(cnf_matrix)
                    SKF += 1
                    # vstack操作的条件是满足两者列数相同！final_labels为[1,1],y_prediction为[n_test_samples,1]
                    # 每执行一次交叉验证都会堆叠一次
                    final_labels = np.vstack([final_labels, y_prediction])
                    # final_probability为[1,3],而y_score为[n_test_samples,3]
                    final_probability = np.vstack([final_probability, y_score])

                # 目前依旧处在(当前超参数组合)累计上述10折交叉验证的结果，并将这些累计10折的结果用于计算和更新下述指标！
                # 用上述10折交叉验证的累计混淆矩阵，来计算三类别的平均准确率(1个数)，best_score也是一个数，所以能比较。
                score = cal_acc(MATRIX)
                # 用以下参数来存储不同超参数组合下的最终值。(第二组组合下的score大于前一组的，那么就把第二组的所有相关指标赋值给best_score、acc、best_matrix等。也就是说，best_score、acc、best_matrix等存储的就是最终代码执行完的最优解)
                if score >= best_score:
                    best_score = score
                    # 计算每个类别在10折上的平均准确率
                    acc = acc1 / 10
                    # 计算每个类别在10折上的平均AUC值
                    auc_four = auc_four1 / 10
                    best_matrix = MATRIX
                    # 更新最新score所对应的超参数组合
                    hidden_layer_sizes1 = hidden_layer_sizes
                    max_iter1 = max_iter
                    # 更新最新score所对应的特征数(也就是说哪个特征数下的score(平均类别准确率)是最优的，那么就选取哪个特征数)
                    ii1 = ii
                    final_acc1 = final_acc
                    # 移除初始零行(因为是vstack拼接)(只取了第二行(索引为1)到最后一行，以及所有列)
                    final_labels1 = final_labels[1:, :]
                    final_probability1 = final_probability[1:, :]
                    best_parameters = {'hidden_layer_sizes': hidden_layer_sizes1, 'max_iter': max_iter1, 'num_features': ii1}
                # 因为要开始下一轮超参数的十折验证了，所以必须初始化为0
                # 此处不需要再将SKF单独置0了，因为最内层循环开始前，已经重置过了
                # 下述更新的是中间过程的参数存储(例如acc是存储最终结果，acc1存储中间结果(用于计算acc))，所以不用担心上述运行后的结果会被下述几句代码置零的问题
                acc1 = [0, 0, 0]
                auc_four1 = [0, 0, 0]
                MATRIX = 0
                final_acc = {}
        print('--------------best_acc of ', ii, 'features: ', best_score, '---------------')
        print("best_parameters:{}".format(best_parameters))
    print('Matrix:')
    # 打印某个特征数下的所有超参数组合执行完后的最佳MATRIX(best_matrix = MATRIX)
    print(best_matrix)
    final_acc1 = final_acc1.values()
    final_acc1 = list(final_acc1)
    final_acc1 = np.array(final_acc1)
    print('acc:', cal_acc(best_matrix))
    print('final_acc:', final_acc1.tolist())

    print("best_parameters:{}".format(best_parameters))
    print('random_state:', random_state)

    end = time.time()
    print("finish searching at ", time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end)))
    print("time-expense:", (end - start) / 60, "minutes")