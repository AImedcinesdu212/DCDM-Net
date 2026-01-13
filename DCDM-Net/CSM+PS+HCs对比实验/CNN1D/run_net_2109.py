import copy
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import random
from torch.utils.data import DataLoader, Dataset
import time
import torch.optim as optim
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import torch.nn.functional as F

def get_y_label():
    multi_class = pd.read_excel(r'/home/xinyu/PycharmProjects/jxy01/CSM+PD+HC数据/原始数据/label.xlsx',
                                sheet_name='Sheet1', header=0, skiprows=0)
    label = np.array(multi_class.iloc[:, 0])
    group = np.array(multi_class.iloc[:, 1])
    id1 = np.array(multi_class.iloc[:, 2])
    label_num = np.array(multi_class.iloc[:, 3])
    return label, group, id1, label_num
class subDataset_train(Dataset):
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
        data_read = data_read.reshape([18, 1803])
        data = torch.Tensor(data_read)
        label = np.array(self.label[index])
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
        data_read = data_read.reshape([18, 1803])
        data = torch.Tensor(data_read)
        label = np.array(self.label[index])
        label = torch.from_numpy(label)
        return data, label
def plot_loss_acc_cure(epoch_list, loss_list, acc_list):
    plt.plot(epoch_list, loss_list)
    plt.plot(epoch_list, acc_list)
    plt.xlabel('Number of Epoch')
    plt.ylabel('loss and val_acc')
    plt.savefig('/home/jxy/PycharmProjects/jxy01/CSM+PD+HC数据/deep/loss_acc.png')
    plt.show()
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
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
class CNN1D(nn.Module):
    def __init__(self, input_channels, num_classes):
        super(CNN1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=input_channels, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)  # 动态处理时间步

        self.fc1 = nn.Linear(128, 100)  # 只用 128 因为池化到 1
        self.fc2 = nn.Linear(100, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.global_avg_pool(x)  # [batch, 128, 1]
        x = x.view(x.shape[0], -1)  # 展平 -> [batch, 128]
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        x1 = nn.Softmax(dim=1)(x)
        return x, x1

if __name__ == '__main__':
    start = time.time()
    print("start searching at ", time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start)))
    random_integer = 2109
    setup_seed(random_integer)
    print('seed:', random_integer)
    criterion = nn.CrossEntropyLoss()

    os.environ[
        "CUDA_VISIBLE_DEVICES"] = '2'  # watch -n 1 nvidia-smi
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:0"

    criterion = criterion.to(device)

    batch_size = 16
    num_classes = 3
    num_epoch = 100
    final_matrix = 0
    final_acc = {}
    final_sen = {}
    final_spe = {}
    final_auc = {}
    final_confusion_matrix = {}
    final_labels = np.zeros([1, 3])
    final_probability = np.zeros([1, 3])

    Label_all, group, id_num, label_num = get_y_label()
    n_splits = 10
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    SKF = 1

    Loss1 = np.zeros((1, num_epoch))
    Loss1_val = np.zeros((1, num_epoch))
    acc_train1 = np.zeros((1, num_epoch))
    acc_val1 = np.zeros((1, num_epoch))

    for train_index, test_index in skf.split(Label_all, Label_all, group):
        net = CNN1D(18, num_classes)
        net = net.to(device)
        optimizer = optim.Adam(net.parameters(), lr=1e-3)
        # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=25,
                                                               threshold=1e-4, threshold_mode='abs', cooldown=0,
                                                               min_lr=1e-5, eps=1e-8)
        print('------------------------------ skf = ', SKF, '------------------------------')
        y_train = Label_all[train_index]
        y_test = Label_all[test_index]
        id_num_train = id_num[train_index]
        id_num_test = id_num[test_index]
        label_num_train = label_num[train_index]
        label_num_test = label_num[test_index]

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
        data_read_1 = data_read_1[1:, :, :]
        data_read_2 = data_read_2[1:, :, :]
        data_read_3 = data_read_3[1:, :, :]
        data_read_1_mean = np.mean(data_read_1, axis=(0, 2), keepdims=True)
        data_read_1_std = np.std(data_read_1, axis=(0, 2), keepdims=True)
        data_read_2_mean = np.mean(data_read_2, axis=(0, 2), keepdims=True)
        data_read_2_std = np.std(data_read_2, axis=(0, 2), keepdims=True)
        data_read_3_mean = np.mean(data_read_3, axis=(0, 2), keepdims=True)
        data_read_3_std = np.std(data_read_3, axis=(0, 2), keepdims=True)

        train_dataset = subDataset_train(y_train, label_num_train)
        test_dataset = subDataset_test(y_test, label_num_test)

        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=5,
                                      drop_last=False)
        test_dataloader = DataLoader(test_dataset, batch_size=len(y_test), shuffle=False, num_workers=0,
                                     drop_last=False)

        Loss = {}
        Epoch = {}
        acc_train = {}
        acc_val = {}
        sen_val = {}
        spe_val = {}
        Loss_val = {}

        best_acc = 0
        best_sen = 0
        best_spe = 0
        best_MATRIX = 0
        best_epoch = 0
        best_labels1 = np.zeros([1, 3])
        best_probability1 = np.zeros([1, 3])

        for epoch in range(num_epoch):
            s = epoch + 1
            running_loss = 0.0
            running_loss_val = 0.0
            MATRIX_train = 0
            MATRIX = 0
            len_input = 0
            len_input_val = 0
            for i, data in enumerate(train_dataloader):
                inputs, labels = data
                net.train()
                inputs, labels = inputs.to(device), labels.to(device)
                len_input = len_input + len(inputs)
                outputs, outputs1 = net(inputs)
                optimizer.zero_grad()

                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

                _, predicted = torch.max(outputs1, 1)
                cnf_matrix = confusion_matrix(labels.cpu().numpy(), predicted.cpu().numpy(), labels=[0, 1, 2])
                MATRIX_train = MATRIX_train + np.array(cnf_matrix)

            Loss[s] = running_loss / len_input
            Epoch[s] = epoch
            acc_train[s] = cal_acc(MATRIX_train)

            with torch.no_grad():
                for j, data in enumerate(test_dataloader):
                    inputs, labels = data
                    inputs, labels = inputs.to(device), labels.to(device)
                    len_input_val = len_input_val + len(inputs)

                    net.eval()
                    outputs, outputs1 = net(inputs)

                    one_hot = torch.zeros(len(y_test), num_classes).long()
                    labels1 = one_hot.scatter_(dim=1, index=labels.cpu().unsqueeze(dim=1),
                                               src=torch.ones(len(y_test), num_classes).long())

                    loss = criterion(outputs, labels)
                    running_loss_val += loss.item()

                    _, predicted = torch.max(outputs1, 1)
                    cnf_matrix = confusion_matrix(labels.cpu().numpy(), predicted.cpu().numpy())
                    MATRIX = MATRIX + np.array(cnf_matrix)
                    acc_val[s] = cal_acc(MATRIX)
                    sen_val[s], spe_val[s] = cal_acc1(MATRIX)

                    if np.array(acc_val[s]) >= best_acc:
                        best_acc = np.array(acc_val[s])
                        best_sen = np.array(sen_val[s])
                        best_spe = np.array(spe_val[s])
                        best_epoch = epoch
                        best_MATRIX = MATRIX

                        best_labels = np.array(labels1)
                        best_probability = outputs1.cpu().numpy()

                        best_classes = labels.cpu().numpy()
                        best_predicted = predicted.cpu().numpy()

                        best_model = copy.deepcopy(net)

            scheduler.step(cal_acc(MATRIX))
            Loss_val[s] = running_loss_val / len_input_val
            print('epoch:', epoch, '------',
                  'loss_train:', np.round(Loss[s], 4), '------',
                  'acc_train:', np.round(acc_train[s], 4), '------',
                  'loss_val:', np.round(Loss_val[s], 4), '------',
                  'acc_val:', np.round(acc_val[s], 4), '------')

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

        Loss1 = Loss1 + Loss
        Loss1_val = Loss1_val + Loss_val
        acc_val1 = acc_val1 + acc_val
        acc_train1 = acc_train1 + acc_train

        final_matrix = final_matrix + best_MATRIX
        print('skf=', SKF, ' best_acc=', best_acc)
        print('best matrix:')
        print(best_MATRIX)

        best_labels1 = np.vstack([best_labels1, best_labels])
        final_labels = np.vstack([final_labels, best_labels])
        best_probability1 = np.vstack([best_probability1, best_probability])
        final_probability = np.vstack([final_probability, best_probability])
        final_acc[SKF] = best_acc
        final_sen[SKF] = best_sen
        final_spe[SKF] = best_spe
        final_auc[SKF] = np.round(np.mean(auc_single(best_labels, best_probability)), 4)
        final_confusion_matrix[SKF] = best_MATRIX
        SKF += 1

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
    final_sen = final_sen.values()
    final_sen = list(final_sen)
    final_sen = np.array(final_sen)
    print('final_sen:', final_sen.tolist())
    final_spe = final_spe.values()
    final_spe = list(final_spe)
    final_spe = np.array(final_spe)
    print('final_spe:', final_spe.tolist())