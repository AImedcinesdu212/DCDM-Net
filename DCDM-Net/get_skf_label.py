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
    print("AUC:", np.round(roc_auc, 4), "mean:", np.round(np.mean(roc_auc), 4))
    return roc_auc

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
    classes = ['HC', 'CSM', 'PS']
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

# 主要作用是测试集
if __name__ == '__main__':
    start = time.time()
    print("start searching at ", time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start)))

    data = pd.read_excel(
           r'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/原始数据/label.xlsx',
           sheet_name='Sheet1', header=0, skiprows=0)
    X = pd.read_excel(
        r'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/最新/决策融合/TS2+fea1080/LSS_dataset/features.xlsx',
        sheet_name='Sheet1', header=0, skiprows=0)
    X = X.iloc[:, :]
    X = X.T
    y = data.iloc[:, 0]
    group = data.iloc[:, 1]
    group = np.array(group)
    skf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    wb = load_workbook(
        '/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/最新/决策融合/TS2+fea1080/LSS_dataset/ture_label_skf.xlsx')
    Skf = 1
    for train_index, test_index in skf.split(X, y, group):
        X_train1 = X.iloc[train_index]
        X_test1 = X.iloc[test_index]
        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        y_test0 = np.array(y_test)
        y_test0 = y_test0.reshape([len(y_test0), 1])


        sheet_name = f'skf{Skf}'
        ws = wb.create_sheet(title=sheet_name)
        for row in y_test0.tolist():
            ws.append(row)
        wb.save(
            '/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/时间序列+特征/最新/决策融合/TS2+fea1080/LSS_dataset/ture_label_skf.xlsx')
        Skf += 1
