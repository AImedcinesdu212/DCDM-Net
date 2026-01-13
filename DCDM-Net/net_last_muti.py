import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, strides=(1, 1)):
        super(BasicResNetBlock, self).__init__()
        kernel_size_conv1 = (9, 9)
        kernel_size_conv2 = (5, 5)

        # Calculate 'same' padding
        padding_conv1 = ((kernel_size_conv1[0] - 1) // 2, (kernel_size_conv1[1] - 1) // 2)
        padding_conv2 = ((kernel_size_conv2[0] - 1) // 2, (kernel_size_conv2[1] - 1) // 2)

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size_conv1, stride=strides, padding=padding_conv1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size_conv2, padding=padding_conv2)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # CBAM Attention
        self.cbam = CBAM(out_channels)

        # Shortcut connection
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1), stride=strides, padding=0)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        # print('1:', out.shape)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        # print('2:', out.shape)
        out = self.bn2(out)

        out = self.cbam(out)
        identity = self.shortcut(identity)
        out += identity

        out = self.relu(out)
        return out
class CBAM(nn.Module):
    def __init__(self, channels, reduction=10):
        super(CBAM, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Linear(channels, channels // reduction, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(channels // reduction, channels, bias=False)
        self.sigmoid_channel = nn.Sigmoid()

        # Spatial Attention
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=(7, 7), padding=(3, 3), bias=False)
        self.sigmoid_spatial = nn.Sigmoid()

    def forward(self, x):
        # Channel Attention Module
        avg_pool = self.avg_pool(x)
        max_pool = self.max_pool(x)

        avg_out = self.fc2(self.relu(self.fc1(avg_pool.view(avg_pool.size(0), -1))))
        max_out = self.fc2(self.relu(self.fc1(max_pool.view(max_pool.size(0), -1))))

        channel_attention = self.sigmoid_channel(avg_out + max_out).unsqueeze(2).unsqueeze(3)

        # Spatial Attention Module
        spatial_avg = torch.mean(x, dim=1, keepdim=True)
        spatial_max, _ = torch.max(x, dim=1, keepdim=True)
        spatial_concat = torch.cat([spatial_avg, spatial_max], dim=1)
        spatial_conv = self.spatial_conv(spatial_concat)
        spatial_attention = self.sigmoid_spatial(spatial_conv)

        # Combine Channel and Spatial Attention
        attention = channel_attention * spatial_attention
        return x * attention
# Define the ResNet model
class ResNet(nn.Module):
    def __init__(self, num_classes=3):
        super(ResNet, self).__init__()
        self.bn0 = nn.BatchNorm2d(6)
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
        self.fc1 = nn.Linear(50, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.float()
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

        x_get = self.fc1(x01)
        # print('fc1:', x_get.shape)
        x = self.fc2(x_get)
        # print('fc2:', x.shape)
        x1 = nn.Softmax(dim=1)(x)
        # print(x1.shape)
        return x, x1
