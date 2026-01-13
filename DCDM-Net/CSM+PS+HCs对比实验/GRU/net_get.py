import torch
import torch.nn as nn
import torch.optim as optim


class GRU_Model(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(GRU_Model, self).__init__()
        # GRU 网络结构
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        # 全连接层
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # 获取 GRU 的输出
        gru_out, hn = self.gru(x)
        # 使用最后一个时间步的隐藏状态进行分类
        out = self.fc(hn[-1])  # 使用最后一层 GRU 的隐藏状态
        out1 = nn.Softmax(dim=1)(out)
        return out, out1
