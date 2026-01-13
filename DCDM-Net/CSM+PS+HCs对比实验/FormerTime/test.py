import matplotlib.pyplot as plt

# 数据
categories = ['HC', 'CSM', 'PS']
values = [0.5, 0.2, 0.3]  # 假设的数值，您可以根据实际情况修改

# 创建柱状图
plt.figure(figsize=(3, 4))
plt.bar(categories, values, color=['green', 'orange', 'blue'])
# 隐藏纵坐标标签和刻度
plt.yticks([])
# 隐藏边框
for spine in plt.gca().spines.values():
    spine.set_visible(False)
# 显示图表
plt.tight_layout()  # 自动调整子图参数，使之填充整个图像区域

# 显示图表
plt.show()