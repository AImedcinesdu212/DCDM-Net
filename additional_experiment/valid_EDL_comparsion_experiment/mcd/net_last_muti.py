import torch
import torch.nn as nn
import torch.nn.functional as F

"""
定义了一个基于ResNet架构的深度学习模型，并集成了CBAM (Convolutional Block Attention Module) 注意力机制
？为什么ResNet模块采用特征图的方式呢？意思是有步态视频/图像吗？
"""
# 带有CBAM注意力机制的ResNet基础残差块
class BasicResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, strides=(1, 1)):
        super(BasicResNetBlock, self).__init__()
        # 两个卷积层的核大小
        kernel_size_conv1 = (9, 9)
        kernel_size_conv2 = (5, 5)

        # Calculate 'same' padding
        # 根据核大小计算的 "same" 填充，确保卷积后空间维度不变（如果 stride=1）
        padding_conv1 = ((kernel_size_conv1[0] - 1) // 2, (kernel_size_conv1[1] - 1) // 2)
        padding_conv2 = ((kernel_size_conv2[0] - 1) // 2, (kernel_size_conv2[1] - 1) // 2)

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size_conv1, stride=strides, padding=padding_conv1)
        self.bn1 = nn.BatchNorm2d(out_channels)  # 批归一化层，用于稳定训练
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size_conv2, padding=padding_conv2)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # CBAM Attention
        self.cbam = CBAM(out_channels)

        # Shortcut connection
        # 跳跃连接 (Shortcut connection)。如果输入输出通道数不同或步长不为1导致尺寸改变，需要使用 1x1 卷积调整 identity 的通道数和空间尺寸，使其与主路径的输出匹配。
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1), stride=strides, padding=0)

    def forward(self, x):
        # 保存原始输入x作为跳跃连接的起点
        identity = x

        out = self.conv1(x)
        # print('1:', out.shape)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        # print('2:', out.shape)
        out = self.bn2(out)

        # 在第二个 BN 之后应用 CBAM 注意力
        out = self.cbam(out)
        # 调整 identity 的通道数和尺寸，使其与主路径的输出 out 兼容。
        identity = self.shortcut(identity)
        # 将主路径的输出与跳跃连接的输出相加，这是残差网络的核心思想
        out += identity

        out = self.relu(out)
        return out

"""
CBAM是一种注意力机制，它包含两个子模块：通道注意力模块(Channel Attention Module)和空间注意力模块(Spatial Attention Module)。
它能让网络学习到在特征图的哪些通道（channel）和哪些空间位置（spatial location）上应该给予更多关注。
"""
class CBAM(nn.Module):
    # channels: 输入特征图的通道数。
    # reduction: 用于通道注意力模块中全连接层（MLP）的降维比率。
    def __init__(self, channels, reduction=10):
        super(CBAM, self).__init__()
        # 自适应平均池化层，将每个通道的空间维度（H, W）池化为 1x1，得到该通道的全局平均信息。
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 自适应最大池化层，将每个通道的空间维度（H, W）池化为 1x1，得到该通道的全局最大信息。
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # 第一个全连接层，将通道数从channels降维到channels//reduction。
        self.fc1 = nn.Linear(channels, channels // reduction, bias=False)
        # ReLU 激活函数
        self.relu = nn.ReLU(inplace=True)
        # 第二个全连接层，将通道数从降维后的维度恢复到 channels。fc1 和 fc2 共同组成一个共享权重的 MLP（多层感知机）。
        # 虽然通道数恢复了，但信息内容和它的表示方式已经发生了根本性的变化。
        # fc1 -> ReLU -> fc2 构成了一个多层感知机 (MLP)，其中 ReLU 引入了非线性。这个非线性是至关重要的。它允许网络学习通道之间非线性的、更复杂的相互依赖关系。
        self.fc2 = nn.Linear(channels // reduction, channels, bias=False)
        # Sigmoid 激活函数，将通道注意力权重缩放到 (0, 1) 之间
        self.sigmoid_channel = nn.Sigmoid()

        # Spatial Attention
        # 卷积层，用于处理空间注意力。它接收两个输入通道（一个是跨通道的平均，一个是跨通道的最大），输出一个通道（空间注意力图）。kernel_size=(7, 7) 和 padding=(3, 3) 确保输出的空间维度与输入相同（padding = (kernel_size - 1) / 2 实现了 "same" padding）。
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=(7, 7), padding=(3, 3), bias=False)
        self.sigmoid_spatial = nn.Sigmoid()

    # 输入x: 形状通常是(Batch_size, Channels, Height, Width)
    def forward(self, x):
        # Channel Attention Module(通道注意力模块)
        # 对x进行平均池化，得到(B, C, 1, 1)。
        avg_pool = self.avg_pool(x)
        # 对x进行最大池化，得到(B, C, 1, 1)。
        max_pool = self.max_pool(x)

        # avg_pool.size()返回一个包含张量每个维度大小的元组，例如 (32, 64, 1, 1)。
        # avg_pool.size(0) 就是获取张量在第0个维度（即 Batch_size 维度）的大小。
        # view(avg_pool.size(0), -1) 就变成了view(Batch_size, -1)。
        # PyTorch 会尝试将 (Batch_size, Channels, 1, 1) 重新整形为 (Batch_size, ?)。
        # (1)原始张量的元素总数为：Batch_size * Channels * 1 * 1 = Batch_size * Channels
        # (2)重新整形后的张量的元素总数也应该是 Batch_size * Channels
        # (3)因此，avg_pool.view(avg_pool.size(0), -1)的作用就是将avg_pool从(Batch_size, Channels, 1, 1) 的形状展平（flatten）为 (Batch_size, Channels)。
        # 之所以展平的原因：因为在CBAM的通道注意力模块中，展平后的结果（形状(Batch_size, Channels)）会作为输入传递给全连接层（nn.Linear）
        # nn.Linear 层（全连接层）期望的输入是一个二维张量，通常是 (Batch_size, Input_features)。
        # 通过 view(avg_pool.size(0), -1) 转换成 (Batch_size, Channels)，就明确告诉 nn.Linear：批次大小是 Batch_size，每个样本有 Channels 个特征。这样就符合了全连接层的输入要求。
        # 综上所述，通过MLP(fc1-relu-fc2)处理，将平均池化结果展平(Batch_size, Channels)
        avg_out = self.fc2(self.relu(self.fc1(avg_pool.view(avg_pool.size(0), -1))))
        # 同理，通过MLP(fc1-relu-fc2)将最大池化结果展平(Batch_size, Channels)
        max_out = self.fc2(self.relu(self.fc1(max_pool.view(max_pool.size(0), -1))))

        # 将MLP的输出相加，通过Sigmoid激活，然后将形状恢复为(B, C, 1, 1)，以便于广播式乘法。
        channel_attention = self.sigmoid_channel(avg_out + max_out).unsqueeze(2).unsqueeze(3)

        # Spatial Attention Module(空间注意力模块)
        spatial_avg = torch.mean(x, dim=1, keepdim=True) # 在通道维度上取平均值，得到 (B, 1, H, W)
        spatial_max, _ = torch.max(x, dim=1, keepdim=True) # 在通道维度上取最大值，得到 (B, 1, H, W)
        spatial_concat = torch.cat([spatial_avg, spatial_max], dim=1) # 将平均和最大结果沿通道维度拼接，得到 (B, 2, H, W)
        spatial_conv = self.spatial_conv(spatial_concat) # 通过 7x7 卷积核处理拼接后的特征
        spatial_attention = self.sigmoid_spatial(spatial_conv)  # 通过Sigmoid激活，得到(B, 1, H, W)的空间注意力图。

        # Combine Channel and Spatial Attention
        # 将通道注意力图和空间注意力图相乘，得到最终的注意力权重。这里的 channel_attention 会自动在空间维度上广播。
        attention = channel_attention * spatial_attention
        # 将原始输入特征x与计算出的注意力权重attention进行元素乘法，以增强重要特征并抑制不重要特征。
        return x * attention

# Define the ResNet model
class ResNet(nn.Module):
    def __init__(self, num_classes=2):
        super(ResNet, self).__init__()
        # 在第一个卷积层之前对输入数据进行批归一化。这通常用于处理输入数据的分布，使其更适合网络。
        # 输入图像通常是3通道 (RGB)，但这里是6通道，这可能意味着输入数据包含额外的特征通道
        self.bn0 = nn.BatchNorm2d(6)
        # 第一个卷积层，将6通道输入转换为64通道，并通过 stride=(2, 2) 将空间尺寸减半。
        self.conv1 = nn.Conv2d(6, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3))
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.max_pool = nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))

        # Three ResNet blocks
        self.res_blocks = nn.Sequential(
            BasicResNetBlock(64, 50),
            BasicResNetBlock(50, 50),
            BasicResNetBlock(50, 50)
        )

        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

        # Fully connected layers
        # 第一个全连接层，将特征向量从 50 维度映射到 128 维度
        self.fc1 = nn.Linear(50, 128)
        # MC-Dropout: 在全连接层之间加入Dropout以启用蒙特卡洛采样的不确定性估计
        self.dropout = nn.Dropout(p=0.5)
        # 第二个全连接层，将 128 维特征映射到 num_classes（3）个输出。
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # x为原始输入数据，形状 (Batch_size, 6, H, W)
        # 确保输入数据是浮点类型，因为神经网络通常处理浮点数。
        x = x.float()
        # 创建一个副本用于前向传播。
        x01 = x
        # print(x.shape)
        x01 = self.bn0(x01)
        x01 = self.conv1(x01)
        # print('conv2D', x01.shape)
        x01 = self.relu(x01)
        x01 = self.max_pool(x01)
        # print('max-pool:', x01.shape)
        x01 = self.bn1(x01)
        x01 = self.res_blocks(x01)
        # print(x01.shape)
        x01 = self.global_avg_pool(x01).view(x01.size(0), -1)
        # print('global-avg-pool:', x01.shape)

        # x_get是经过所有卷积、池化、残差块和第一个全连接层处理后的特征向量（形状为 (Batch_size, 128)）
        # 在训练和推理（进行MC Dropout时）均应用Dropout
        x_get = self.fc1(x01)
        x_get = self.relu(x_get)
        x_get = self.dropout(x_get)

        # print('fc1:', x_get.shape)

        # 第二个全连接层，得到原始的logits输出
        # self.fc2 会将 128 维的特征映射到 num_classes（这里是 3）维的输出。
        # x 的形状是 (Batch_size, num_classes)，其中每个元素就是对应类别的logit。这是模型对每个类别的“原始分数”。
        x = self.fc2(x_get)

        # print('fc2:', x.shape)

        # 在分类任务中，神经网络的最后一层通常是全连接层，它的输出是针对每个类别的“分数”。这些分数通常被称为 logits

        # 对logits应用Softmax激活，得到每个类别的概率分布
        # dim=1 表示 Softmax 将在张量的第二个维度（即类别维度）上进行操作。这意味着对于批次中的每个样本，都会计算其类别的概率分布。
        x1 = nn.Softmax(dim=1)(x)
        # print(x1.shape)
        # 返回原始 logits (x) 和 Softmax 概率 (x1)。通常在训练时使用 x（结合 CrossEntropyLoss），在推理时使用 x1 来获取预测概率。
        # PyTorch中的nn.CrossEntropyLoss 已经内部集成了Softmax激活，因此如果使用nn.CrossEntropyLoss，应该直接将模型的原始logits(x)传递给它，而不是经过Softmax后的概率x1
        # nn.CrossEntropyLoss 会先对 logits 进行 Softmax 运算，然后计算交叉熵损失。
        # 所以，在训练循环中，会这样做：loss = criterion(model(input)[0], target_labels) (这里model(input)[0]就是x，而不是x1)
        return x, x1
