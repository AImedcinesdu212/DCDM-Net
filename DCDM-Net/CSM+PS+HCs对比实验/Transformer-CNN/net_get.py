import torch
import torch.nn as nn
import torch.optim as optim


class CNN_Transformer(nn.Module):
    def __init__(self, input_dim, num_classes, num_heads=8, num_layers=2, hidden_dim=128):
        super(CNN_Transformer, self).__init__()

        # **CNN 提取局部时间特征**
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # **GRU 处理全局时间关系**
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=num_heads)
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)

        # **分类层**
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # **CNN 提取特征**
        x = x.permute(0, 2, 1)  # 调整维度: [batch, feature_dim, seq_length]
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x)  # 降维

        # **GRU 处理长序列**
        x = x.permute(2, 0, 1)  # GRU 需要 [seq_length, batch, feature_dim]
        x = self.transformer_encoder(x)

        # **取最后一个时间步**
        x = x[-1, :, :]
        x = self.fc(x)
        x1 = nn.Softmax(dim=1)(x)
        return x, x1
