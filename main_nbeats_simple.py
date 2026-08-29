"""
经典N-BEATS: Neural Basis Expansion Analysis for Time Series
模型架构：
    使用N-BEATS网络对收盘价序列进行1步超前预测
    不使用MEMD分解，仅使用原始收盘价数据
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.io import loadmat
from pathlib import Path


# ══════════════════════════════════════════════════════════════════
# N-BEATS模型定义
# ══════════════════════════════════════════════════════════════════

class NBeatsBlock(nn.Module):
    """N-BEATS的基本块"""
    def __init__(self, input_size, theta_size, hidden_size=256, num_layers=4):
        super().__init__()
        self.input_size = input_size
        self.theta_size = theta_size

        # 全连接层堆叠
        layers = [nn.Linear(input_size, hidden_size), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
        self.fc_stack = nn.Sequential(*layers)

        # Theta层：用于生成反向投影(backcast)和前向投影(forecast)的系数
        self.theta_b = nn.Linear(hidden_size, theta_size)
        self.theta_f = nn.Linear(hidden_size, theta_size)

    def forward(self, x):
        """
        x: [batch_size, input_size]
        返回: backcast [batch_size, input_size], forecast [batch_size, 1]
        """
        h = self.fc_stack(x)
        theta_b = self.theta_b(h)
        theta_f = self.theta_f(h)

        # 对于简单的通用块，直接使用线性基函数
        # backcast: 重构输入
        backcast = theta_b[:, :self.input_size]
        # forecast: 预测未来1步
        forecast = theta_f[:, 0:1]

        return backcast, forecast


class NBeatsNet(nn.Module):
    """N-BEATS网络（简化版，通用架构）"""
    def __init__(self, input_size, num_stacks=2, num_blocks_per_stack=3,
                 hidden_size=256, num_layers=4):
        super().__init__()
        self.input_size = input_size
        self.num_stacks = num_stacks
        self.num_blocks_per_stack = num_blocks_per_stack

        # 创建多个堆叠(stacks)，每个堆叠包含多个块(blocks)
        self.stacks = nn.ModuleList()
        for _ in range(num_stacks):
            stack = nn.ModuleList()
            for _ in range(num_blocks_per_stack):
                block = NBeatsBlock(
                    input_size=input_size,
                    theta_size=input_size + 1,  # backcast size + forecast size
                    hidden_size=hidden_size,
                    num_layers=num_layers
                )
                stack.append(block)
            self.stacks.append(stack)

    def forward(self, x):
        """
        x: [batch_size, input_size]
        返回: forecast [batch_size, 1]
        """
        residual = x
        forecast_sum = 0

        # 遍历所有堆叠和块
        for stack in self.stacks:
            for block in stack:
                backcast, forecast = block(residual)
                residual = residual - backcast  # 残差连接
                forecast_sum = forecast_sum + forecast

        return forecast_sum


# ══════════════════════════════════════════════════════════════════
# 数据加载与预处理
# ══════════════════════════════════════════════════════════════════

def load_dataset(dataset_name='SandP_Index'):
    """加载.mat格式的数据集"""
    data_path = Path('Benchmarks') / f'{dataset_name}.mat'
    loaded = loadmat(str(data_path))
    data = loaded['data']  # N×1: 收盘价数据

    # 提取收盘价（已经是单列数据）
    close_price = data.flatten()

    print(f'\n[{dataset_name}] 加载完成: {len(close_price)}样本（仅使用收盘价）')
    return close_price, dataset_name


def prepare_data(close_price, lookback=10, train_ratio=0.8):
    """
    准备训练和测试数据

    参数:
        close_price: 收盘价序列
        lookback: 回看窗口大小（用多少个历史点预测下一个点）
        train_ratio: 训练集比例

    返回:
        X_train, y_train, X_test, y_test, 归一化参数
    """
    # 训练/测试划分（8:2比例）
    split_idx = int(len(close_price) * train_ratio)
    train_data = close_price[:split_idx]
    test_data = close_price[split_idx:]

    print(f'数据划分(8:2): 训练集={len(train_data)} | 测试集={len(test_data)}')

    # Min-Max归一化到[0,1]（使用训练集的统计量）
    mn_tr = train_data.min()
    mx_tr = train_data.max()
    rng_tr = mx_tr - mn_tr
    if rng_tr < 1e-10:
        rng_tr = 1.0

    train_data_norm = (train_data - mn_tr) / rng_tr
    test_data_norm = (test_data - mn_tr) / rng_tr

    # 构建输入输出对：使用lookback个历史点预测下一个点
    def create_sequences(data, lookback):
        X, y = [], []
        for i in range(len(data) - lookback):
            X.append(data[i:i+lookback])
            y.append(data[i+lookback])
        return np.array(X), np.array(y)

    X_train, y_train = create_sequences(train_data_norm, lookback)
    X_test, y_test = create_sequences(test_data_norm, lookback)

    # 转换为PyTorch张量
    X_train = torch.FloatTensor(X_train)
    y_train = torch.FloatTensor(y_train).unsqueeze(1)
    X_test = torch.FloatTensor(X_test)
    y_test = torch.FloatTensor(y_test).unsqueeze(1)

    norm_params = {'min': mn_tr, 'max': mx_tr, 'range': rng_tr}

    return X_train, y_train, X_test, y_test, norm_params, test_data


# ══════════════════════════════════════════════════════════════════
# 训练与预测
# ══════════════════════════════════════════════════════════════════

def train_model(model, X_train, y_train, max_epochs=100, batch_size=32,
                learning_rate=0.001, device='cpu'):
    """训练N-BEATS模型"""
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 创建数据加载器
    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True
    )

    model.train()
    for epoch in range(max_epochs):
        epoch_loss = 0
        for batch_X, batch_y in dataloader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if (epoch + 1) % 20 == 0:
            avg_loss = epoch_loss / len(dataloader)
            print(f'  Epoch [{epoch+1}/{max_epochs}], Loss: {avg_loss:.6f}')

    return model


def predict(model, X_test, device='cpu'):
    """使用训练好的模型进行预测"""
    model.eval()
    with torch.no_grad():
        X_test = X_test.to(device)
        predictions = model(X_test)
    return predictions.cpu().numpy()


def calculate_metrics(actual, predicted):
    """计算评价指标"""
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    mae = np.mean(np.abs(actual - predicted))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100

    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    r2 = 1 - ss_res / ss_tot

    return rmse, mae, mape, r2


# ══════════════════════════════════════════════════════════════════
# 主程序
# ══════════════════════════════════════════════════════════════════

def main(dataset_name='SandP_Index'):
    start_time = time.time()
    np.random.seed(1)
    torch.manual_seed(1)

    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 数据集配置
    close_price, dataset_name = load_dataset(dataset_name)

    # N-BEATS超参数配置
    lookback = 20               # 回看窗口（用过去20个点预测下一个点）
    num_stacks = 2              # 堆叠数
    num_blocks_per_stack = 3    # 每个堆叠的块数
    hidden_size = 128           # 隐藏层大小
    num_layers = 4              # 每个块的全连接层数
    max_epochs = 100            # 最大训练轮数
    batch_size = 32             # 小批量大小
    learning_rate = 0.001       # 学习率

    print(f'\n[{dataset_name}] [N-BEATS] 超参数配置:')
    print(f'  回看窗口 = {lookback}')
    print(f'  堆叠数 = {num_stacks}')
    print(f'  每堆叠块数 = {num_blocks_per_stack}')
    print(f'  隐藏层大小 = {hidden_size}')
    print(f'  全连接层数 = {num_layers}')
    print(f'  最大训练轮数 = {max_epochs}')
    print(f'  小批量大小 = {batch_size}')
    print(f'  学习率 = {learning_rate}\n')

    # 数据准备
    X_train, y_train, X_test, y_test, norm_params, test_data = prepare_data(
        close_price, lookback=lookback
    )

    print(f'训练样本数: {len(X_train)}, 测试样本数: {len(X_test)}')

    # 创建N-BEATS模型
    model = NBeatsNet(
        input_size=lookback,
        num_stacks=num_stacks,
        num_blocks_per_stack=num_blocks_per_stack,
        hidden_size=hidden_size,
        num_layers=num_layers
    )

    print(f'\n[{dataset_name}] [N-BEATS] 开始训练模型...')
    model = train_model(
        model, X_train, y_train,
        max_epochs=max_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device
    )
    print(f'[{dataset_name}] [N-BEATS] 训练完成\n')

    # 预测
    print(f'[{dataset_name}] [N-BEATS] 开始预测...')
    y_pred_norm = predict(model, X_test, device=device)

    # 反归一化到原始尺度
    predicted_values = y_pred_norm * norm_params['range'] + norm_params['min']
    actual_values = test_data[lookback:]  # 对应的真实值

    print(f'[{dataset_name}] [N-BEATS] 预测完成\n')

    # 计算评价指标
    rmse, mae, mape, r2 = calculate_metrics(actual_values, predicted_values.flatten())

    total_time = time.time() - start_time

    # 输出结果
    print(f'\n[{dataset_name}] ┌─ 预测结果（测试集 {len(actual_values)}点）─────────────────────────────┐')
    print(f'[{dataset_name}] │  RMSE  = {rmse:.6e}')
    print(f'[{dataset_name}] │  MAE   = {mae:.6e}')
    print(f'[{dataset_name}] │  MAPE  = {mape:.4f}%')
    print(f'[{dataset_name}] │  R²    = {r2:.6f}')
    print(f'[{dataset_name}] │  运行时间 = {total_time:.2f} 秒')
    print(f'[{dataset_name}] └──────────────────────────────────────────────────────┘\n')

    return {
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'r2': r2,
        'time': total_time,
        'predictions': predicted_values,
        'actuals': actual_values
    }


if __name__ == '__main__':
    # 默认使用SSE_Index数据集，可以修改为其他数据集
    # 可选: 'SSE_Index', 'HSI_Index', 'SandP_Index'
    results = main(dataset_name='SandP_Index')
