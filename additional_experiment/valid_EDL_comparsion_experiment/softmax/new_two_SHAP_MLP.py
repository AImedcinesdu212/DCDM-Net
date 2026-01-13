import pandas as pd
import numpy as np
import shap
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import time
import warnings

"""
总结——acc1含义：在一个超参数组合的所有10次交叉验证结束后，acc1中的每个元素是对应类别在所有10折上的准确率之和。
score含义：代表了当前超参数组合下，模型在所有10次交叉验证中，所有类别准确率的“平均的平均”。
acc含义：存储了迄今为止表现最佳的超参数组合对应的每个类别的平均准确率。

SHAP值的计算本质上是比较"当某个特征存在时模型的预测"和"当该特征不存在时模型的预测"的差异。
“特征不存在”的概念在实际数据中很难直接表示。SHAP库通过从背景数据集中随机抽取样本来模拟“特征不存在”的情况。
例如，当要评估某个样本的某个特征的SHAP值时，SHAP会将该样本的这个特征值替换为背景数据集中对应特征的某个值，然后观察模型预测的变化。
"""

if __name__ == '__main__':
    # 了解程序运行时间点，同时过滤掉不必要的警告输出。
    start = time.time()
    print("start searching at ", time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start)))
    warnings.filterwarnings("ignore", message="Usage of np.ndarray subset")


    # 加载数据
    # 读取标签和分组数据
    # data为sheet=label工作簿中的信息(标签和分组信息)
    data = pd.read_excel(r'/root/need_code/feature_3kinds.xlsx', sheet_name='label', header=0, skiprows=0)
    # 读取特征数据(原始特征数据为1080*665行、1列(每行只有一个数字)，DataFrame格式也为1080*665行一列)
    # X为特征数据(718200,)
    X = pd.read_csv(r'/root/need_code/3kinds-feature.txt', header=None)
    # np.array() 会将得到的(718200, 1)dataframe转换为一个 (718200,) 的一维 NumPy 数组，或者 (718200, 1) 的二维数组，具体取决于 Pandas 的内部表示和 NumPy 的转换行为
    # 原始的feature_3kinds.xlsx中的数据存储形式便是(1080,665)，所以先将其重塑为这种格式，再进行转置
    # 转置是因为机器学习模型通常期望的输入格式是 (n_samples, n_features)，即 每一行代表一个样本，每一列代表一个特征。
    X = np.array(X).reshape((1080, 500)).T
    # 此时X为(665, 1080)，将X再次转化为Pandas DataFrame，方便后续使用iloc进行索引。
    X = pd.DataFrame(X)
    # 获取标签信息
    y = data.iloc[:, 0]
    # 获取分组信息
    group = data.iloc[:, 1]
    # 将分组信息转化为Numpy数组，这通常用于GroupKFold或StratifiedGroupKFold
    # 因为StratifiedGroupKFold 类的 split 方法，特别是其 group 参数，通常期望一个 NumPy 数组或者是一个类似列表的可迭代对象。
    group = np.array(group)
    # 实例化一个MinMaxScaler，用于将特征数据X缩放到 [0, 1] 范围。
    scaler = MinMaxScaler()
    # 实例化一个分层分组10折交叉验证器
    skf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)


    # 初始化一个列表，用于累积每次交叉验证的每个类别（2个类别）的准确率。
    acc1 = [0, 0]
    # 记录最佳平均准确率
    best_score = 0
    # 记录累积的混淆矩阵（初始化为0）
    MATRIX = 0

    # 超参数搜索与模型训练（嵌套循环）。使用两层嵌套循环来对 MLPClassifier 的两个超参数进行网格搜索
    # 这两个arange的步长和范围设定使得它们实际上只测试一个值，所以这部分代码不是真正意义上的网格搜索，而是固定了这两个参数的值进行运行。
    # 参数1——隐藏层的大小——只测80
    for hidden_layer_sizes in np.arange(80, 90, 10):
        # 参数2——max_iter最大迭代次数——只测500
        for max_iter in np.arange(500, 600, 100):
            # X为(500, 1080)的特征数据
            # 获得数据集
            for train_index, test_index in skf.split(X, y, group):
                # train_index(包含所有被分配到训练集中的样本的原始索引)是一个数组。例如array([5, 12, 23, 30, 41, 55, 67, 78, 89, 94])
                X_train1 = X.iloc[train_index]
                # test_index(包含所有被分配到测试集中的样本的原始索引)是一个数组
                X_test1 = X.iloc[test_index]
                y_train = y.iloc[train_index]
                y_test = y.iloc[test_index]
                # 使用训练集数据拟合归一化器
                scaler.fit(X_train1)
                # 对训练集和测试集数据进行归一化
                X_train = scaler.transform(X_train1)
                X_test = scaler.transform(X_test1)

                # 实例化一个MLPClassifier
                model = MLPClassifier(hidden_layer_sizes=(hidden_layer_sizes,),  # 隐藏层大小
                                        activation='relu',  # 激活函数
                                        solver='adam',  # 优化算法
                                        max_iter=max_iter,  # 最大迭代次数
                                        random_state=42)
                # 在训练数据上训练模型
                model.fit(X_train, y_train)
                # 标签处理 (独热编码转换)

                # np.mat() 是 NumPy 中用于创建**矩阵（matrix）**对象的函数。
                # 当 y_test（一个一维的Pandas Series）被传递给 np.mat() 时，它会被转换为一个 NumPy 矩阵对象。
                # 如果 y_test 是一个形如 [0, 1, 2, 0, 1] 的一维 Series，np.mat() 会将其转换为一个 N行 1列 的矩阵。
                # .A是 NumPy 矩阵对象的一个属性，用于将其转换回标准的 NumPy ndarray（数组），也是1行N列
                # 总结：将 y_test（可能是一维的 Pandas Series 或 NumPy 数组）转换成一个 N行1列的二维NumPy数组。N就是y_test的长度
                y_true1 = (np.mat(y_test)).A
                # 将第一步得到的 (N, 1) 形状的二维数组，变回 N个元素的一维NumPy数组
                y_true = y_true1.ravel()
                # tolist是NumPy数组的一个方法，用于将NumPy数组转换为Python列表
                # 变量名y_true1被重用了，它现在存储的是一个Python列表，而不是最初的二维NumPy数组
                y_true1 = y_true.tolist()
                for j in range(len(y_true1)):
                    if y_true1[j] == 1:
                        y_true1[j] = [1, 0]
                    if y_true1[j] == 2:
                        y_true1[j] = [0, 1]
                # 此处的y_true1可能暂时无用
                y_true1 = np.array(y_true1)
                # 获取模型在测试集上的预测类别
                y_prediction = model.predict(X_test)
                # 获取模型在测试集上预测每个类别的概率
                # y_score为(n_test_samples, n_classes) 的二维NumPy数组，其中每一行代表一个样本，每一列代表该样本属于某个类别的预测概率。
                y_score = model.predict_proba(X_test)
                y_score = np.array(y_score)


                # 这里的y_true是第二步得到的 一维 NumPy 数组(ravel展平)，而不是经过独热编码后的 y_true1
                # 混淆矩阵 confusion_matrix 和 model.predict 都是直接使用原始整数标签的
                # 利用真实标签类别和预测标签类别计算混淆矩阵，对于一个K分类问题，混淆矩阵是一个KxK的方阵。
                # confusion_matrix的行代表真实类别 (True Label)，列代表预测类别 (Predicted Label)
                # cnf_matrix[i, j] 表示真实类别为 i 但被预测为 j 的样本数量。
                cnf_matrix = confusion_matrix(y_true, y_prediction, labels=[1, 2])


                # 计算各项指标（TP, FP, FN, TN, ACC）
                # cnf_matrix与下述各项指标的获得均为Numpy数组
                # cnf_matrix.sum(axis=0)：计算每一列的总和。sum(axis=0)[j] 表示所有被预测为类别j的样本总数（无论其真实类别是什么）。
                FP = cnf_matrix.sum(axis=0) - np.diag(cnf_matrix)
                # cnf_matrix.sum(axis=1)：计算每一行的总和。sum(axis=1)[i] 表示真实类别为 i 的所有样本总数。
                FN = cnf_matrix.sum(axis=1) - np.diag(cnf_matrix)
                # np.diag()函数提取矩阵的对角线元素。
                # 对于多分类问题，TP是一个数组，其中 TP[i] 表示类别 i 被正确预测为类别 i 的数量。
                # 这正是对角线元素：cnf_matrix[0,0] 是 TP_0，cnf_matrix[1,1] 是 TP_1，cnf_matrix[2,2] 是 TP_2。
                TP = np.diag(cnf_matrix)
                # cnf_matrix.sum()整个混淆矩阵中所有元素的总和，即所有样本的总数。
                # 标量减去数组，标量会被广播
                TN = cnf_matrix.sum() - (FP + FN + TP)
                # 将 TP, FP, FN, TN 这四个NumPy数组的元素数据类型强制转换为浮点型。
                FP = FP.astype(float)
                FN = FN.astype(float)
                TP = TP.astype(float)
                TN = TN.astype(float)

                # 这里计算的是每个类别 (Class-wise) 的准确率，而不是整体准确率。
                # 这是一个元素级除法。它会计算 ACC 数组，其中 ACC[i] = (TP[i] + TN[i]) / (TP[i] + FP[i] + FN[i] + TN[i])
                ACC = (TP + TN) / (TP + FP + FN + TN)
                for i in range(len(ACC)):
                    if 0 <= ACC[i] <= 10:
                        ACC[i] = ACC[i]
                    else:
                        ACC[i] = float(0)
                # cnf_matrix 本身就是 NumPy 数组
                matrix = np.array(cnf_matrix)

                # acc1 (初始化为 [0, 0]) 是一个列表，用于累积所有 10 折交叉验证中每个类别的准确率。
                # ACC 是一个 NumPy 数组，包含了当前折叠中每个类别的准确率。
                # 列表与 NumPy 数组相加的行为是元素级的。所以，如果 ACC 是 [acc_0, acc_1, acc_2]，acc1 就会更新为 [acc1_0 + acc_0, acc1_1 + acc_1, acc1_2 + acc_2]。
                acc1 = acc1 + ACC
                # MATRIX (初始化为 0) 用于累积所有 10 折交叉验证的混淆矩阵。
                # 如前所述，NumPy数组与标量相加时，标量会广播为零矩阵，然后进行元素级加法。最终MATRIX会成为一个累加了所有折叠混淆矩阵的NumPy数组。
                MATRIX = MATRIX + cnf_matrix

            # 这行代码在所有10折交叉验证循环完成后（即内层for循环结束后，但还在hidden_layer_sizes和max_iter的外层循环内）执行。
            # np.mean(acc1)：计算 acc1 列表中三个类别累积准确率的平均值。这个平均值代表了所有折叠所有类别的累加准确率。
            # 由于进行了 10 折交叉验证，acc1 中的每个元素都是 10 折的总和。所以，除以 10 得到的是平均每折的、每个类别的平均准确率。
            # 这个 score 是当前超参数组合（hidden_layer_sizes 和 max_iter）的最终评估分数。
            score = np.mean(acc1) / 10
            # 这是一个典型的超参数搜索逻辑。
            # 如果当前超参数组合得到的score（平均准确率）比之前记录的best_score更高，则更新以下值
            if score > best_score:
                best_score = score
                acc = acc1 / 10
                best_matrix = MATRIX
                hidden_layer_sizes1 = hidden_layer_sizes
                max_iter1 = max_iter
                best_parameters = {'hidden_layer_sizes': hidden_layer_sizes1, 'max_iter': max_iter1}
            # 在一个超参数组合的所有 10 次交叉验证结束后，重新将acc1和MATRIX初始化为0
            acc1 = [0, 0]
            MATRIX = 0
    # 字典用于存储最佳超参数。当外层循环（hidden_layer_sizes和max_iter）结束时，打印出最优参数和对应的准确率
    best_parameters = {'hidden_layer_sizes': hidden_layer_sizes1, 'max_iter': max_iter1}
    print('hidden_layer_sizes', hidden_layer_sizes1, 'max_iter', max_iter1)
    print('acc:', best_score)

#-----------shap部分-----------#
    # shap.initjs()
    # 复制原始特征数据(将最开始的pd格式的X转化为数组，然后再复制)
    feature_value = np.array(X).copy()
    # 直接根据 X 的列数生成特征名，避免依赖 label 表头
    feature_name = [f'f{i+1}' for i in range(X.shape[1])]
    # 注意这里是新的实例，而不是上面训练部分的那个
    scaler = MinMaxScaler()
    # 此处针对的是整个数据集X进行fit和transform（归一化/标准化）
    scaler.fit(X)
    X = scaler.transform(X)
    # 使用K-means聚类从所有特征数据中选择3个代表性样本作为SHAP解释的背景数据。这通常用于KernelExplainer，以降低计算复杂度。
    # 为 shap.KernelExplainer准备背景数据(background data)或参考数据(reference data)。
    # X_summary是一个NumPy数组，其中包含从原始特征数据中选择的代表性样本。
    # shap.kmeans 返回的X_summary通常就是这3个聚类中心（或最接近中心的样本）。形状应该为(3, 1080)
    X_summary = shap.kmeans(X, 3)
    # 重新实例化一个MLPClassifier模型，使用之前找到的最佳超参数。
    model1 = MLPClassifier(hidden_layer_sizes=(hidden_layer_sizes1,),  # 隐藏层大小
                          activation='relu',  # 激活函数
                          solver='adam',  # 优化算法
                          max_iter=max_iter1,  # 最大迭代次数
                          random_state=42)
    # 在全部数据 (X, y) 上训练最终的模型。这是用于SHAP解释的模型。
    # 注意特征数据X的标签是y，而不是上面的feature_name
    model = model1.fit(X, y)
    # 为shap.KernelExplainer定义一个预测函数。
    # lambda表达式：lambda是Python中创建匿名（无名）函数的关键字。  lambda 参数: 表达式。  等价于def predict_fn(X):return model.predict_proba(X)。
    # 这个函数的作用就是调用你训练好的 MLP 模型的 predict_proba 方法，并返回预测的类别概率。SHAP解释器将使用这个函数来理解模型是如何做出预测的。
    predict_fn = lambda X: model.predict_proba(X)
    # 传入解释器需要的两个关键因素
    explainer = shap.KernelExplainer(predict_fn, data=X_summary)
    print('X before SHAP:', X.shape)
    # 计算每个样本(所有样本)每个特征的SHAP值
    shap_values = explainer.shap_values(X)
    sv = np.array(shap_values)
    print('shap_values shape:', sv.shape)

    # 兼容不同返回维度顺序：
    # - (n_classes, n_samples, n_features)
    # - (n_samples, n_features, n_classes)
    # - (n_samples, n_features)
    if sv.ndim == 3:
        if sv.shape[1] == X.shape[1]:
            # (n_samples, n_features, n_classes)
            abs_value = np.abs(sv)
            feat_importance = abs_value.mean(axis=(0, 2))
        elif sv.shape[2] == X.shape[1]:
            # (n_classes, n_samples, n_features)
            abs_value = np.abs(sv)
            feat_importance = abs_value.mean(axis=(0, 1))
        else:
            raise ValueError('Unexpected SHAP shape; cannot locate feature axis')
    elif sv.ndim == 2:
        # (n_samples, n_features)
        feat_importance = np.abs(sv).mean(axis=0)
    else:
        raise ValueError('Unsupported SHAP output shape')

    print('feat_importance shape:', feat_importance.shape)
    # 按重要性降序排序特征列
    order = np.argsort(-feat_importance)
    # 使用原始特征值矩阵按列重排并导出（列名同样按顺序重排）
    X_sorted = feature_value[:, order]
    feature_name_sorted = np.array(feature_name)[order]
    df_out = pd.DataFrame(X_sorted, columns=feature_name_sorted)
    print('df_out shape:', df_out.shape)
    # 额外导出特征重要性向量（按降序，与列顺序一致）
    df_importance = pd.DataFrame({
        'feature': feature_name_sorted,
        'importance': feat_importance[order]
    })
    # 保存为供第二、三阶段使用的 500x1080 原始特征矩阵（列已按SHAP重要性排序）及重要性列表
    with pd.ExcelWriter(r'/root/need_code/MLP_shap_values1.xlsx') as writer:
        df_out.to_excel(writer, sheet_name='Sheet1', index=False, header=True)
        df_importance.to_excel(writer, sheet_name='Importance', index=False, header=True)

    # 计算总体准确率
    acc_low = (best_matrix[0, 0] + best_matrix[1, 1]) / sum(sum(best_matrix))
    print('Matrix:')
    print(best_matrix)
    print('ACC:', np.round(acc, 5), 'mean:', np.mean(acc))
    print(acc_low)
    print("best_parameters:{}".format(best_parameters))
    end = time.time()
    print("finish searching at ", time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end)))
    print("time-expense:", (end - start) / 60, "minutes")
