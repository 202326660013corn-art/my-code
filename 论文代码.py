import akshare as ak
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from scipy.stats import norm
import warnings

warnings.filterwarnings('ignore')  # 忽略部分 pandas 的安全警告，保持控制台整洁


# ==========================================
# 0. 论文模型基准：传统 Black-Scholes 解析解
# ==========================================
def black_scholes_call(S, K, T, r, sigma):
    """计算传统的欧式看涨期权 B-S 解析解价格"""
    T = np.maximum(T, 1e-5)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return np.maximum(call_price, 0.0)


# ==========================================
# 1. 论文研究对象设置与合法数据采集
# ==========================================
print(">>> 第一步：正在通过开源接口获取实证数据...")

# 【论文实证参数设定】: 必须明确具体的研究对象以保证实验可复现
# 请根据实际情况修改这三个参数（以 2024年某平值合约为例
TARGET_OPTION_CODE = "10011104"      # 实证对象：50ETF购4月2900
STRIKE_PRICE_K = 2.90                # 实证对象：行权价格
EXPIRY_DATE_STR = '2026-04-22'       # 实证对象：26年4月法定到期日

try:
    # 1.1 合法获取期权日线数据 (使用 AKShare 官方封装接口)
    df_opt_raw = ak.option_sse_daily_sina(symbol=TARGET_OPTION_CODE)
    df_opt = pd.DataFrame()
    df_opt['date'] = pd.to_datetime(df_opt_raw.iloc[:, 0]).dt.normalize()
    # 自动适配列名（由于官方接口列名可能为中文或英文）
    close_col_opt = [c for c in df_opt_raw.columns if 'close' in c.lower() or '收盘' in c][0]
    df_opt['c'] = pd.to_numeric(df_opt_raw[close_col_opt], errors='coerce')

    # 1.2 合法获取标的资产 (50ETF) 日线不复权数据 (使用东方财富开源接口)
    df_s_raw = ak.fund_etf_hist_em(symbol="510050", period="daily", start_date="20220101", end_date="20300101",
                                   adjust="")
    df_s = pd.DataFrame()
    df_s['date'] = pd.to_datetime(df_s_raw['日期']).dt.normalize()
    df_s['S'] = pd.to_numeric(df_s_raw['收盘'], errors='coerce')
    df_s['S'] = df_s['S'].ffill().bfill()  # 处理停牌或数据断点

    # 1.3 数据对齐与清洗
    df = pd.merge(df_opt, df_s, on='date', how='inner').dropna(subset=['S', 'c'])
    df = df.sort_values('date').reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("合并后样本数为 0，请检查合约代码是否有效或日期是否匹配。")
    print(f"-> 数据准备完毕，有效实证样本数: {len(df)} 交易日")

except Exception as e:
    print(f"数据处理出错，请检查网络或参数: {e}")
    exit()

# ==========================================
# 2. 核心特征工程 (映射物理/金融变量)
# ==========================================
print("\n>>> 第二步：特征变量计算 (Moneyness x 与 Time tau)...")
r = 0.025  # 设定无风险利率 (假设恒定)
sigma = 0.20  # 设定标的波动率 (假设恒定)
expiry = pd.to_datetime(EXPIRY_DATE_STR)

# 计算剩余年限 (T-t)
df['T_t'] = (expiry - df['date']).dt.days / 365.0
df.loc[df['T_t'] <= 0, 'T_t'] = 1 / 365.0

# 论文核心公式：
# x 代表期权的实值/虚值程度 (Moneyness)
# tau 代表包含波动率在内的无量纲时间流逝
df['x'] = np.log(df['S'] / STRIKE_PRICE_K)
df['tau'] = 0.5 * (sigma ** 2) * df['T_t']
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=['x', 'tau', 'c'])

# 转换为神经网络张量并标准化 (StandardScaler 对神经网络极其重要)
X = df[['x', 'tau']].values.astype(np.float32)
y_true = df['c'].values.reshape(-1, 1).astype(np.float32)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_tensor = torch.FloatTensor(X_scaled)
y_tensor = torch.FloatTensor(y_true)

# ==========================================
# 3. 物理启发式神经网络结构 (MLP)
# ==========================================
print("\n>>> 第三步：构建并训练用于求解 B-S 方程的 MLP 神经网络...")


class OptionMLP(nn.Module):
    def __init__(self):
        super(OptionMLP, self).__init__()
        # 论文推荐的 2-32-32-1 架构，使用 Tanh 保持偏微分方程解的平滑性
        self.net = nn.Sequential(
            nn.Linear(2, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
            nn.ReLU()  # 合法金融约束：期权价值非负
        )

    def forward(self, x):
        return self.net(x)


model = OptionMLP()
optimizer = optim.Adam(model.parameters(), lr=0.005)
criterion = nn.MSELoss()

# 开启训练
epochs = 1000
for epoch in range(epochs):
    pred = model(X_tensor)
    loss = criterion(pred, y_tensor)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 200 == 0:
        print(f"Epoch [{epoch + 1}/{epochs}], MSE Loss: {loss.item():.6f}")

# ==========================================
# 4. 实证结果对比与可视化
# ==========================================
print("\n>>> 第四步：计算论文评价指标并生成对比图表...")
model.eval()
with torch.no_grad():
    y_pred_mlp = model(X_tensor).numpy()

# 基准模型计算
y_pred_bs = black_scholes_call(df['S'].values, STRIKE_PRICE_K, df['T_t'].values, r, sigma)

# 误差统计 (对标论文表格)
mae_mlp = mean_absolute_error(y_true, y_pred_mlp)
rmse_mlp = np.sqrt(mean_squared_error(y_true, y_pred_mlp))
mae_bs = mean_absolute_error(y_true, y_pred_bs)
rmse_bs = np.sqrt(mean_squared_error(y_true, y_pred_bs))

print("-" * 40)
print("模型误差实证对比 (越小越好):")
print(f"MLP 神经网络   -> MAE: {mae_mlp:.6f}, RMSE: {rmse_mlp:.6f}")
print(f"传统 B-S 模型  -> MAE: {mae_bs:.6f},  RMSE: {rmse_bs:.6f}")
print("-" * 40)

# 绘制学术标准的对比图表
plt.figure(figsize=(10, 6), dpi=120)
plt.plot(df['date'], y_true, label='Actual Market Price', color='#1f77b4', linewidth=2)
plt.plot(df['date'], y_pred_mlp, label='MLP Predicted Price', color='#2ca02c', linestyle='--')
plt.plot(df['date'], y_pred_bs, label='Black-Scholes Analytical', color='#d62728', linestyle=':')

plt.title(f"Empirical Comparison of Option Pricing Models\n(Contract: {TARGET_OPTION_CODE}, Strike: {STRIKE_PRICE_K})",
          fontsize=14)
plt.xlabel("Trading Date", fontsize=12)
plt.ylabel("Option Price (CNY)", fontsize=12)
plt.legend(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()