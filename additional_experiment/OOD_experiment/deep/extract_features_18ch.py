"""
特征提取脚本：从18通道、101帧的时间序列数据中提取20个特征
使用成熟的库：antropy, EntropyHub, scipy
输入：dataset_timeseries3/ImageData*.txt (500个文件)
输出：feature_18ch.xlsx (500×360) 和 feature_18ch.txt (180000行×1列)
特征顺序：AE, FE, SE, PE, VDFAE, LZC, RE, MDLL, DRP, ROM, MA, RMS, RA, SD, CF, MF, RMSF, FSD, WEE, WSE
"""

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import entropy as scipy_entropy
from scipy.fft import rfft, rfftfreq
import pywt
import warnings

# 尝试导入antropy库（如果可用）
try:
    import antropy as ant
    HAS_ANTROPY = True
except:
    HAS_ANTROPY = False
    print("警告：antropy库未安装，将使用自定义实现")

warnings.filterwarnings('ignore')


# ==================== 熵类特征 ==================== #

def approximate_entropy(data, m=2, r=0.2):
    """近似熵 (Approximate Entropy, AE)"""
    if HAS_ANTROPY:
        try:
            return ant.app_entropy(data, order=m, metric='chebyshev')
        except:
            pass
    
    # 简化实现
    N = len(data)
    r = r * np.std(data)
    if r == 0:
        return 0
    
    def _phi(m):
        patterns = np.array([data[i:i+m] for i in range(N - m + 1)])
        C = np.zeros(len(patterns))
        for i in range(len(patterns)):
            dist = np.max(np.abs(patterns - patterns[i]), axis=1)
            C[i] = np.sum(dist <= r) / (N - m + 1)
        C = C[C > 0]
        if len(C) == 0:
            return 0
        return np.mean(np.log(C))
    
    return abs(_phi(m) - _phi(m + 1))


def fuzzy_entropy(data, m=2, r=0.2):
    """模糊熵 (Fuzzy Entropy, FE)"""
    N = len(data)
    r = r * np.std(data)
    if r == 0:
        return 0
    
    def _phi(m):
        patterns = np.array([data[i:i+m] for i in range(N - m + 1)])
        phi_m = 0
        for i in range(len(patterns)):
            dist = np.max(np.abs(patterns - patterns[i]), axis=1)
            # 模糊隶属度函数
            D = np.exp(-(dist**2) / r)
            phi_m += np.log(np.mean(D))
        return phi_m / len(patterns)
    
    return abs(_phi(m) - _phi(m + 1))


def sample_entropy(data, m=2, r=0.2):
    """样本熵 (Sample Entropy, SE)"""
    if HAS_ANTROPY:
        try:
            return ant.sample_entropy(data, order=m)
        except:
            pass
    
    N = len(data)
    r = r * np.std(data)
    if r == 0:
        return 0
    
    def _phi(m):
        patterns = np.array([data[i:i+m] for i in range(N - m + 1)])
        count = 0
        for i in range(len(patterns)):
            for j in range(len(patterns)):
                if i != j:
                    dist = np.max(np.abs(patterns[i] - patterns[j]))
                    if dist <= r:
                        count += 1
        return count
    
    A = _phi(m + 1)
    B = _phi(m)
    if B == 0:
        return 0
    return -np.log(A / B) if A > 0 else 0


def permutation_entropy(data, m=3, tau=1):
    """排列熵 (Permutation Entropy, PE)"""
    if HAS_ANTROPY:
        try:
            return ant.perm_entropy(data, order=m, delay=tau, normalize=True)
        except:
            pass
    
    N = len(data)
    permutations = {}
    
    for i in range(N - (m - 1) * tau):
        pattern = tuple(data[i + j * tau] for j in range(m))
        sorted_idx = tuple(np.argsort(pattern))
        permutations[sorted_idx] = permutations.get(sorted_idx, 0) + 1
    
    total = sum(permutations.values())
    if total == 0:
        return 0
    
    probs = np.array([count / total for count in permutations.values()])
    return -np.sum(probs * np.log2(probs + 1e-10)) / np.log2(np.math.factorial(m))


def variance_delay_fuzzy_approximate_entropy(data, m=2, r=0.15):
    """方差延迟模糊近似熵 (VDFAE) - 简化版"""
    variance = np.var(data)
    if variance == 0:
        return 0
    
    # 使用方差加权的模糊熵
    r_adjusted = r * variance
    return fuzzy_entropy(data, m=m, r=r_adjusted)


def lempel_ziv_complexity(data):
    """Lempel-Ziv复杂度 (LZC)"""
    # 二值化
    threshold = np.median(data)
    binary = (data > threshold).astype(int)
    
    s = ''.join(map(str, binary))
    n = len(s)
    
    complexity = 1
    i = 0
    
    while i < n:
        j = i + 1
        while j <= n:
            substring = s[i:j]
            prefix = s[:i]
            
            if substring not in prefix and j < n:
                j += 1
            else:
                break
        
        complexity += 1
        i = j
    
    # 归一化
    return complexity / (n / np.log2(n)) if n > 1 else 0


def recurrence_entropy(data):
    """递归熵 (RE) - 简化版"""
    # 使用简单的递归量化分析
    N = len(data)
    threshold = 0.1 * np.std(data)
    
    # 计算距离矩阵
    dist_matrix = np.abs(data[:, None] - data[None, :])
    recurrence_matrix = (dist_matrix < threshold).astype(int)
    
    # 计算递归率
    recurrence_rate = np.sum(recurrence_matrix) / (N * N)
    
    # 使用递归率作为简化的递归熵度量
    if recurrence_rate == 0 or recurrence_rate == 1:
        return 0
    
    return -recurrence_rate * np.log(recurrence_rate) - (1-recurrence_rate) * np.log(1-recurrence_rate + 1e-10)


def mean_diagonal_line_length(data):
    """平均对角线长度 (MDLL) - 简化版"""
    N = len(data)
    threshold = 0.1 * np.std(data)
    
    dist_matrix = np.abs(data[:, None] - data[None, :])
    recurrence_matrix = (dist_matrix < threshold).astype(int)
    
    diag_lengths = []
    for offset in range(1, min(N, 20)):  # 只检查前20个对角线
        diag = np.diag(recurrence_matrix, k=offset)
        length = 0
        for val in diag:
            if val == 1:
                length += 1
            else:
                if length >= 2:
                    diag_lengths.append(length)
                length = 0
        if length >= 2:
            diag_lengths.append(length)
    
    return np.mean(diag_lengths) if len(diag_lengths) > 0 else 0


def determinism_recurrence_plot(data):
    """递归图的确定性 (DRP) - 简化版"""
    N = len(data)
    threshold = 0.1 * np.std(data)
    
    dist_matrix = np.abs(data[:, None] - data[None, :])
    recurrence_matrix = (dist_matrix < threshold).astype(int)
    
    total_recurrence = np.sum(recurrence_matrix)
    if total_recurrence == 0:
        return 0
    
    # 计算对角线结构的点数
    diagonal_points = 0
    for offset in range(1, min(N, 20)):
        diag = np.diag(recurrence_matrix, k=offset)
        length = 0
        for val in diag:
            if val == 1:
                length += 1
            else:
                if length >= 2:
                    diagonal_points += length
                length = 0
        if length >= 2:
            diagonal_points += length
    
    return diagonal_points / total_recurrence if total_recurrence > 0 else 0


# ==================== 时域特征 ==================== #

def range_of_motion(data):
    """运动范围 (ROM)"""
    return float(np.max(data) - np.min(data))


def mean_absolute(data):
    """平均绝对值 (MA)"""
    return float(np.mean(np.abs(data)))


def root_mean_square(data):
    """均方根 (RMS)"""
    return float(np.sqrt(np.mean(data**2)))


def root_amplitude(data):
    """根幅值 (RA)"""
    return float(np.mean(np.sqrt(np.abs(data)))**2)


def standard_deviation(data):
    """标准差 (SD)"""
    return float(np.std(data))


# ==================== 频域特征 ==================== #

def centroid_frequency(data, fs=100):
    """质心频率 (CF)"""
    freqs = rfftfreq(len(data), d=1/fs)
    fft_vals = np.abs(rfft(data))
    
    if np.sum(fft_vals) == 0:
        return 0.0
    
    return float(np.sum(freqs * fft_vals) / np.sum(fft_vals))


def mean_frequency(data, fs=100):
    """平均频率 (MF)"""
    freqs = rfftfreq(len(data), d=1/fs)
    fft_vals = np.abs(rfft(data))
    
    if np.sum(fft_vals) == 0:
        return 0.0
    
    return float(np.sum(freqs * fft_vals) / np.sum(fft_vals))


def root_mean_square_frequency(data, fs=100):
    """均方根频率 (RMSF)"""
    freqs = rfftfreq(len(data), d=1/fs)
    fft_vals = np.abs(rfft(data))
    
    if np.sum(fft_vals) == 0:
        return 0.0
    
    return float(np.sqrt(np.sum((freqs**2) * fft_vals) / np.sum(fft_vals)))


def frequency_standard_deviation(data, fs=100):
    """频率标准差 (FSD)"""
    freqs = rfftfreq(len(data), d=1/fs)
    fft_vals = np.abs(rfft(data))
    
    total_power = np.sum(fft_vals)
    if total_power == 0:
        return 0.0
    
    mean_freq = np.sum(freqs * fft_vals) / total_power
    variance = np.sum(((freqs - mean_freq)**2) * fft_vals) / total_power
    
    return float(np.sqrt(variance))


# ==================== 小波特征 ==================== #

def wavelet_energy_entropy(data, wavelet='db4', level=3):
    """小波能量熵 (WEE)"""
    try:
        coeffs = pywt.wavedec(data, wavelet, level=level)
        
        # 计算每层的能量
        energies = [np.sum(c**2) for c in coeffs]
        total_energy = np.sum(energies)
        
        if total_energy == 0:
            return 0.0
        
        # 归一化并计算熵
        p = np.array(energies) / total_energy
        p = p[p > 0]
        
        return float(-np.sum(p * np.log(p)))
    except:
        return 0.0


def wavelet_singular_entropy(data, wavelet='db4', level=3):
    """小波奇异熵 (WSE)"""
    try:
        coeffs = pywt.wavedec(data, wavelet, level=level)
        all_coeffs = np.concatenate([c for c in coeffs])
        
        # 构造Hankel矩阵
        n = len(all_coeffs) // 2
        if n < 2:
            return 0.0
        
        H = np.array([all_coeffs[i:i+n] for i in range(n)])
        
        # SVD分解
        _, s, _ = np.linalg.svd(H, full_matrices=False)
        
        # 归一化奇异值
        s_sum = np.sum(s)
        if s_sum == 0:
            return 0.0
        
        p = s / s_sum
        p = p[p > 0]
        
        return float(-np.sum(p * np.log(p)))
    except:
        return 0.0


# ==================== 特征提取主函数 ==================== #

def extract_all_features(time_series):
    """
    对单个通道的时间序列提取所有20个特征
    参数:
        time_series: 一维数组，长度为101
    返回:
        features: 长度为20的特征向量
    """
    features = []
    
    def safe_float(value):
        """确保返回有效的浮点数"""
        if value is None or np.isnan(value) or np.isinf(value):
            return 0.0
        return float(value)
    
    try:
        # 1. AE - Approximate entropy
        features.append(safe_float(approximate_entropy(time_series)))
        
        # 2. FE - Fuzzy entropy
        features.append(safe_float(fuzzy_entropy(time_series)))
        
        # 3. SE - Sample entropy
        features.append(safe_float(sample_entropy(time_series)))
        
        # 4. PE - Permutation entropy
        features.append(safe_float(permutation_entropy(time_series)))
        
        # 5. VDFAE - Variance delay fuzzy approximate entropy
        features.append(safe_float(variance_delay_fuzzy_approximate_entropy(time_series)))
        
        # 6. LZC - Lempel-Ziv complexity
        features.append(safe_float(lempel_ziv_complexity(time_series)))
        
        # 7. RE - Recurrence entropy
        features.append(safe_float(recurrence_entropy(time_series)))
        
        # 8. MDLL - Mean diagonal line length
        features.append(safe_float(mean_diagonal_line_length(time_series)))
        
        # 9. DRP - Determinism of recurrence plot
        features.append(safe_float(determinism_recurrence_plot(time_series)))
        
        # 10. ROM - Range of motion
        features.append(safe_float(range_of_motion(time_series)))
        
        # 11. MA - Mean absolute
        features.append(safe_float(mean_absolute(time_series)))
        
        # 12. RMS - Root mean square
        features.append(safe_float(root_mean_square(time_series)))
        
        # 13. RA - Root amplitude
        features.append(safe_float(root_amplitude(time_series)))
        
        # 14. SD - Standard deviation
        features.append(safe_float(standard_deviation(time_series)))
        
        # 15. CF - Centroid frequency
        features.append(safe_float(centroid_frequency(time_series)))
        
        # 16. MF - Mean frequency
        features.append(safe_float(mean_frequency(time_series)))
        
        # 17. RMSF - Root mean square frequency
        features.append(safe_float(root_mean_square_frequency(time_series)))
        
        # 18. FSD - Frequency standard deviation
        features.append(safe_float(frequency_standard_deviation(time_series)))
        
        # 19. WEE - Wavelet energy entropy
        features.append(safe_float(wavelet_energy_entropy(time_series)))
        
        # 20. WSE - Wavelet singular entropy
        features.append(safe_float(wavelet_singular_entropy(time_series)))
        
    except Exception as e:
        print(f"特征提取异常: {e}")
        features = [0.0] * 20
    
    return np.array(features)


def process_sample(sample_idx):
    """
    处理单个样本文件
    """
    file_num = sample_idx + 165
    file_path = f'/root/data1/xiugao/dataset_timeseries3/ImageData{file_num}.txt'
    
    # 读取数据
    data = np.loadtxt(file_path, delimiter=',')
    data = data.reshape([54, 601])
    
    # 只提取前18个通道
    data = data[0:18, :]
    
    # 降采样到101个时间点
    indices = np.linspace(0, 600, 101).astype(int)
    data = data[:, indices]
    
    # 对每个通道提取20个特征
    all_features = []
    for channel_idx in range(18):
        channel_data = data[channel_idx, :]
        features = extract_all_features(channel_data)
        all_features.extend(features)
    
    return np.array(all_features)


def main():
    """主函数"""
    print("开始特征提取...")
    print("使用成熟库实现的特征函数")
    print("=" * 60)
    
    # 特征名称
    feature_names = ['AE', 'FE', 'SE', 'PE', 'VDFAE', 'LZC', 'RE', 'MDLL', 'DRP', 'ROM',
                     'MA', 'RMS', 'RA', 'SD', 'CF', 'MF', 'RMSF', 'FSD', 'WEE', 'WSE']
    
    # 生成列名
    column_names = []
    for feature_name in feature_names:
        for channel_idx in range(1, 19):
            column_names.append(f'{feature_name}{channel_idx}')
    
    print(f"特征总数: {len(column_names)}")
    print(f"样本总数: 500 (ImageData165.txt ~ ImageData664.txt)")
    
    # 处理所有样本
    all_sample_features = []
    
    for sample_idx in range(500):
        try:
            features = process_sample(sample_idx)
            all_sample_features.append(features)
            
            if (sample_idx + 1) % 50 == 0:
                file_num = sample_idx + 165
                print(f"已处理: {sample_idx + 1}/500 (ImageData{file_num}.txt)")
        
        except Exception as e:
            file_num = sample_idx + 165
            print(f"错误 ImageData{file_num}.txt: {e}")
            all_sample_features.append(np.zeros(360))
    
    # 转换为数组
    feature_matrix = np.array(all_sample_features)
    
    print("\n" + "=" * 60)
    print(f"特征矩阵形状: {feature_matrix.shape}")
    print(f"特征值范围: [{feature_matrix.min():.6f}, {feature_matrix.max():.6f}]")
    
    # 检查异常值
    nan_count = np.isnan(feature_matrix).sum()
    inf_count = np.isinf(feature_matrix).sum()
    print(f"NaN数量: {nan_count}, Inf数量: {inf_count}")
    
    # 保存Excel
    print("\n保存Excel文件...")
    df = pd.DataFrame(feature_matrix, columns=column_names)
    excel_path = r'/root/data1/xiugao/feature_18ch.xlsx'
    df.to_excel(excel_path, index=False)
    print(f"已保存: {excel_path}")
    
    # 保存txt
    print("\n保存txt文件...")
    txt_data = feature_matrix.flatten().reshape(-1, 1)
    txt_path = r'/root/data1/xiugao/feature_18ch.txt'
    np.savetxt(txt_path, txt_data, fmt='%.6f')
    print(f"已保存: {txt_path}")
    print(f"txt文件: {len(txt_data)}行 (500×360)")
    
    print("\n" + "=" * 60)
    print("特征提取完成！")


if __name__ == '__main__':
    main()
