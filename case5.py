"""
余弦退火＋自适应权重＋全连接＋soap＋时间范围限制＋随机均匀采样数据
Learning Rate and Gradient Changes
"""
import numpy as np
import scipy
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
import sys
import importlib
import os
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, '/xs/new/soap')  # 添加soap.py文件所在目录的路径

import soap
from soap import SOAP

import torch.optim.lr_scheduler as lr_scheduler
from scipy.interpolate import griddata

# 设置保存目录
SAVE_DIR = '最好'  # 这里可以自己定义文件夹名称
os.makedirs(SAVE_DIR, exist_ok=True)

# 设置时间范围限制
TIME_START_INDEX = 4    # 开始时间索引
TIME_END_INDEX = 199    # 结束时间索引

# 数据采样率（取值0-1之间）
# 1.0表示使用所有数据，0.5表示随机使用50%的数据，以此类推
DATA_SAMPLING_RATE = 0.02  # 可以调整此参数来测试不同的采样率

# 训练参数
epochs = 100000  # 训练代数
h = 10000  # 画图网格密度
N = 10000  # 内点配置点数

# 物理参数
mu0 = 4 * np.pi * 1e-7
mi = 1.67e-27
no = 1e19
rho = no * mi
eta = 1e-5
a = 0.5
k = 1 / a
psic = 1e-4
B0 = 0.2
tau_r = mu0 * (a ** 2) / eta
va = B0 / np.sqrt(mu0 * rho)
tau_a = a / va
m = 1000

# 设置设备和数据类型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
dtype = torch.float32

# 固定随机种子以确保可重复性
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# 加载和采样数据 - 统一数据处理逻辑
def load_data():
    try:
        # 加载psi数据
        mat_data = scipy.io.loadmat('psi-1000.mat')
        psi = mat_data['data']
        psi = psi/psic
        t = mat_data['t'].flatten()[:, None]
        x = mat_data['x'].flatten()[:, None]
        t = t/tau_a
        x = x/a

        # 加载phi数据
        mat_data1 = scipy.io.loadmat('phi-1000.mat')
        phi = mat_data1['data']
        phi = -phi*k*B0*tau_a/psic
        
        print(f"原始数据形状: psi: {psi.shape}, phi: {phi.shape}")
        print(f"时间点数量: {psi.shape[0]}, 空间点数量: {psi.shape[1]}")
        
        # 应用时间范围限制
        psi_limited = psi[TIME_START_INDEX:TIME_END_INDEX+1, :]
        phi_limited = phi[TIME_START_INDEX:TIME_END_INDEX+1, :]
        t_limited = t[TIME_START_INDEX:TIME_END_INDEX+1]
        
        print(f"限制后数据形状: psi: {psi_limited.shape}, phi: {phi_limited.shape}")
        print(f"限制后时间点数量: {psi_limited.shape[0]}, 空间点数量: {psi_limited.shape[1]}")
        
        # 创建网格
        X, T = np.meshgrid(x.flatten(), t_limited.flatten())
        
        # 转换为完整数据的张量
        psi_tensor = torch.from_numpy(psi_limited).to(device, dtype=torch.float32)
        phi_tensor = torch.from_numpy(phi_limited).to(device, dtype=torch.float32)
        X_tensor = torch.from_numpy(X).to(device, dtype=torch.float32)
        T_tensor = torch.from_numpy(T).to(device, dtype=torch.float32)
        
        # 无论采样率如何，都统一创建采样数据
        # 扁平化所有数据
        X_flat = X.flatten()
        T_flat = T.flatten()
        psi_flat = psi_limited.flatten()
        phi_flat = phi_limited.flatten()
        
        # 计算总点数
        total_points = X_flat.shape[0]
        
        if DATA_SAMPLING_RATE < 1.0:
            # 实际进行采样
            print(f"执行数据采样，采样率: {DATA_SAMPLING_RATE*100:.1f}%")
            
            # 计算需要采样的点数
            sample_size = int(total_points * DATA_SAMPLING_RATE)
            
            # 生成随机索引
            indices = np.random.choice(total_points, sample_size, replace=False)
            
            # 采样数据
            X_sampled = X_flat[indices]
            T_sampled = T_flat[indices]
            psi_sampled = psi_flat[indices]
            phi_sampled = phi_flat[indices]
        else:
            # 使用全部数据作为"采样"数据
            print(f"使用全部数据 (100% 采样)")
            indices = np.arange(total_points)
            X_sampled = X_flat
            T_sampled = T_flat
            psi_sampled = psi_flat
            phi_sampled = phi_flat
        
        # 可视化采样点分布
        # 首先找出T_sampled的最小值和最大值
        t_min = np.min(T_sampled)
        t_max = np.max(T_sampled)

        # 计算从t_min到t_max的线性映射到TIME_START_INDEX到TIME_END_INDEX的函数
        # 这将把归一化时间值转换回原始索引
        def map_to_index(t):
            return TIME_START_INDEX + (TIME_END_INDEX - TIME_START_INDEX) * (t - t_min) / (t_max - t_min)

        # 创建新的散点图，但使用映射后的索引值
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111)

        # 将T_sampled映射到索引空间
        T_indices = map_to_index(T_sampled)

        # ── 绘制散点图 ─────────────────────────────────────────────────────
        ax.scatter(X_sampled, T_indices, s=1, alpha=0.5, color='red')

# 轴标签和标题
        ax.set_xlabel('x',fontsize=14)
        ax.set_ylabel('t',fontsize=14)
        ax.set_title(f'Sampling Points ({DATA_SAMPLING_RATE*100:.1f}%)')

# x 轴范围
        ax.set_xlim(-1.0, 1.0)

# === ① y 轴范围改到 0–200 =========================================
        ax.set_ylim(0, 200)
# ==================================================================

# 自定义刻度
        y_ticks = [0, 50, 100, 150, 200]          # ← ② y‑ticks 也同步修改
        ax.set_yticks(y_ticks)

        x_ticks = [-1.0, -0.5, 0.0, 0.5, 1.0]
        ax.set_xticks(x_ticks)

# 显示四条边框
        for spine in ax.spines.values():
            spine.set_visible(True)

        ax.xaxis.set_ticks_position('bottom')
        ax.yaxis.set_ticks_position('left')

# === ③ 更新左右边框的可见区间 =====================================
        ax.spines['left'].set_bounds(0, 200)
        ax.spines['right'].set_bounds(0, 200)
# ==================================================================
        ax.spines['bottom'].set_bounds(-1.0, 1.0)
        ax.spines['top'].set_bounds(-1.0, 1.0)

        plt.subplots_adjust(left=0.15, right=0.95, bottom=0.1, top=0.85)
        ax.tick_params(axis='both', labelsize=12)   # 把字号调大

# 保存图像
        plt.savefig(f'{SAVE_DIR}/2lastsampling_distribution_{DATA_SAMPLING_RATE:.2f}.pdf',
            dpi=300, bbox_inches='tight')
        plt.close()

        
        # 统一将采样数据转换为张量
        X_tensor_sampled = torch.from_numpy(X_sampled).to(device, dtype=torch.float32).reshape(-1, 1)
        T_tensor_sampled = torch.from_numpy(T_sampled).to(device, dtype=torch.float32).reshape(-1, 1)
        psi_tensor_sampled = torch.from_numpy(psi_sampled).to(device, dtype=torch.float32).reshape(-1, 1)
        phi_tensor_sampled = torch.from_numpy(phi_sampled).to(device, dtype=torch.float32).reshape(-1, 1)
        
        return psi_tensor, phi_tensor, X_tensor, T_tensor, x, t_limited, X_tensor_sampled, T_tensor_sampled, psi_tensor_sampled, phi_tensor_sampled
            
    except Exception as e:
        print(f"加载数据时出错: {e}")
        return None, None, None, None, None, None, None, None, None, None

# 加载数据
psi, phi, X, T, x, t, X_sampled, T_sampled, psi_sampled, phi_sampled = load_data()

if psi is None:
    print("无法加载数据，程序退出")
    sys.exit(1)

print("数据加载成功")
print(f"t dtype: {t.dtype}")
print(f"x shape: {x.shape}")
print(f"x dtype: {x.dtype}")
print(f"psi dtype: {psi.dtype}")
print(f"psi shape: {psi.shape}")

# Domain and Sampling
def interior_1(N=N, m=m):
    # 内点
    x = 2 * torch.rand(N, 1) - 1
    t = torch.rand(N, 1) * m
    cond = torch.zeros_like(x)
    x = x.to(device)
    t = t.to(device)
    cond = cond.to(device)
    return x.requires_grad_(True), t.requires_grad_(True), cond

def interior_2(N=N, m=m):
    # 内点
    x = 2 * torch.rand(N, 1) - 1
    t = torch.rand(N, 1) * m
    cond = torch.zeros_like(x)
    x = x.to(device)
    t = t.to(device)
    cond = cond.to(device)
    return x.requires_grad_(True), t.requires_grad_(True), cond

# 统一数据获取函数，不使用默认参数
def data_psi():
    # 始终使用采样数据
    return X_sampled.requires_grad_(True), T_sampled.requires_grad_(True), psi_sampled

def data_phi():
    # 始终使用采样数据
    return X_sampled.requires_grad_(True), T_sampled.requires_grad_(True), phi_sampled

# 物理信息神经网络模型
class PINN(torch.nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        
        # 共享网络
        self.shared_net = torch.nn.Sequential(
            torch.nn.Linear(2, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32),
            torch.nn.Tanh()
        )
        
        # psi输出网络
        self.output_net1 = torch.nn.Sequential(
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 1)
        )
        
        # phi输出网络
        self.output_net2 = torch.nn.Sequential(
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 1)
        )

    def forward(self, x):
        # 共享特征提取
        shared_features = self.shared_net(x)
        
        # 分支预测
        psin1 = self.output_net1(shared_features)
        phin = self.output_net2(shared_features)
        
        return psin1, phin


# 初始化模型和优化器
complex_mse_loss = torch.nn.MSELoss().to(device)
u = PINN().to(device)

# 使用SOAP优化器
opt = SOAP(u.parameters(), lr=3e-4, betas=(0.95, 0.95), weight_decay=0.01, precondition_frequency=10)

# 使用余弦退火学习率调度
scheduler = lr_scheduler.CosineAnnealingLR(opt, T_max=80000, eta_min=6e-7)

def gradients(u, x, order=1):
    # 自动求导函数
    if order == 1:
        return torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                                   create_graph=True,
                                   only_inputs=True, )[0]
    else:
        return gradients(gradients(u, x), x, order=order - 1)

# PDE损失函数
def l_interior_1(u):
    # 损失函数L1
    x, t, cond = interior_1()
    psin1, phin = u(torch.cat([t, x], dim=1))
    return complex_mse_loss(
        gradients(psin1, t, 1) - x * phin - (tau_a / tau_r) * (gradients(psin1, x, 2) - k ** 2 * a ** 2 * psin1), cond)

def l_interior_2(u):
    # 损失函数L2
    x, t, cond = interior_2()
    psin1, phin = u(torch.cat([t, x], dim=1))
    return complex_mse_loss(
        gradients(gradients(phin, x, 2), t, 1) - k ** 2 * a ** 2 * gradients(phin, t, 1) + (k * a) ** 2 * x * (
                    gradients(psin1, x, 2) - k ** 2 * a ** 2 * psin1), cond)

# 统一损失函数逻辑
def l_data_psi(u):
    X, T, cond = data_psi()
    # 统一使用torch.cat而不是根据条件使用不同的连接方法
    X_star = torch.cat([T, X], dim=1)
    psin1, phin = u(X_star)
    return complex_mse_loss(psin1, cond)

def l_data_phi(u):
    X, T, cond = data_phi()
    # 统一使用torch.cat而不是根据条件使用不同的连接方法
    X_star = torch.cat([T, X], dim=1)
    psin1, phin = u(X_star)
    return complex_mse_loss(phin, cond)

# 计算单个损失对应的梯度范数的辅助函数
def compute_grad_norm_for_loss(loss, model):
    model.zero_grad()
    loss.backward(retain_graph=True)
    
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    
    total_norm = total_norm ** 0.5
    return total_norm

# 自适应权重类
class AdaptiveWeights:
    def __init__(self, num_losses, initial_weights=None, alpha=0.1, eps=1e-8):
        """
        初始化自适应权重
        
        参数:
        num_losses (int): 损失项数量
        initial_weights (list, 可选): 初始权重，默认为均等权重
        alpha (float): 平衡因子，控制自适应速度
        eps (float): 数值稳定性的小常数
        """
        if initial_weights is None:
            initial_weights = [1.0] * num_losses
        
        self.weights = torch.tensor(initial_weights, device=device, requires_grad=False)
        self.loss_history = torch.ones(num_losses, device=device)
        self.alpha = alpha
        self.eps = eps
    
    def update(self, current_losses):
        """
        根据当前损失更新权重
        
        参数:
        current_losses (list): 当前迭代的各损失项
        """
        current_losses = torch.tensor(current_losses, device=device)
        
        # 使用指数移动平均更新损失历史
        self.loss_history = (1 - self.alpha) * self.loss_history + self.alpha * current_losses
        
        # 计算权重的反比关系: 损失小的项获得较大的权重
        inverse_losses = 1.0 / (self.loss_history + self.eps)
        
        # 归一化权重，使其总和为损失项数量
        normalized_weights = inverse_losses / (torch.sum(inverse_losses) / len(inverse_losses))
        
        self.weights = normalized_weights
        
        return self.weights
    
    def get_weights(self):
        """
        获取当前权重
        """
        return self.weights.detach().cpu().numpy()

# 更明确的标签名称
clearer_labels = [
    'Psi PDE Loss',           # interior_1
    'Phi PDE Loss',           # interior_2
    'Psi Data Loss',          # data_psi
    'Phi Data Loss'           # data_phi
]

# 初始化自适应权重
loss_names = clearer_labels

# 设置初始权重，为phi相关损失提供更高的初始权重
initial_weights = [1.0, 1.0, 1.0, 1.0]
adaptive_weights = AdaptiveWeights(len(loss_names), initial_weights=initial_weights, alpha=0.2)

# 添加用于存储权重历史的列表
weight_history = []
lr_history = []  # 用于记录学习率变化
grad_norm_history = []  # 用于记录总梯度范数

# 添加用于存储各损失项梯度范数的列表
grad_norms_interior_1 = []
grad_norms_interior_2 = []
grad_norms_data_psi = []
grad_norms_data_phi = []

# 训练损失历史记录
losses_total = []
losses_interior_1 = []
losses_interior_2 = []
losses_data_psi = []
losses_data_phi = []

# 训练循环
print(f"开始训练，时间范围: {TIME_START_INDEX}-{TIME_END_INDEX}，总epoch数: {epochs}，采样率: {DATA_SAMPLING_RATE*100:.1f}%")
start_time = time.time()
for i in range(epochs):
    if i < 80000:
        # 前80000次使用余弦退火
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
    else:
        # 80000次后固定为最低学习率
        for param_group in opt.param_groups:
            param_group['lr'] = 3e-7
        current_lr = 3e-7
    lr_history.append(current_lr)
    
    opt.zero_grad()
    
    # 计算各个损失项
    l1 = l_interior_1(u)
    l2 = l_interior_2(u)
    l3 = l_data_psi(u)
    l4 = l_data_phi(u)
    
    # 每隔一定周期计算各损失项的梯度范数
    if i % 100 == 0 or i < 10:  # 前几轮和每100轮计算一次各损失的梯度范数
        grad_norm_l1 = compute_grad_norm_for_loss(l1, u)
        grad_norm_l2 = compute_grad_norm_for_loss(l2, u)
        grad_norm_l3 = compute_grad_norm_for_loss(l3, u)
        grad_norm_l4 = compute_grad_norm_for_loss(l4, u)
        
        # 记录梯度范数
        grad_norms_interior_1.append((i, grad_norm_l1))
        grad_norms_interior_2.append((i, grad_norm_l2))
        grad_norms_data_psi.append((i, grad_norm_l3))
        grad_norms_data_phi.append((i, grad_norm_l4))
        
        # 重置梯度，准备计算正常的反向传播
        opt.zero_grad()
    
    # 收集当前损失值
    current_losses = [l1.item(), l2.item(), l3.item(), l4.item()]
    
    # 每500个epoch更新一次权重
    if i % 500 == 0:
        weights = adaptive_weights.update(current_losses)
    else:
        weights = adaptive_weights.weights
    
    # 记录权重历史
    weight_history.append(adaptive_weights.get_weights())
    
    # 计算加权总损失
    l = weights[0] * l1 + weights[1] * l2 + weights[2] * l3 + weights[3] * l4
    
    l.backward()
    
    # 计算总梯度范数
    total_norm = 0
    for p in u.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    grad_norm_history.append(total_norm)
    
    opt.step()
    
    # 记录原始损失（不带权重）
    losses_total.append(l.item())
    losses_interior_1.append(l1.item())
    losses_interior_2.append(l2.item())
    losses_data_psi.append(l3.item())
    losses_data_phi.append(l4.item())
    
    if i % 10 == 0:
        print(f"Epoch {i}, Total loss = {l.item()}")
        print(f"Current learning rate: {current_lr}")
        print(f"Weights: {adaptive_weights.get_weights()}")
        print(f"l1 ({clearer_labels[0]}) = {l1.item()}")
        print(f"l2 ({clearer_labels[1]}) = {l2.item()}")
        print(f"l3 ({clearer_labels[2]}) = {l3.item()}")
        print(f"l4 ({clearer_labels[3]}) = {l4.item()}")
        
        # 计算并打印当前经过的时间
        current_time = time.time()
        elapsed_time = current_time - start_time
        print(f"已经过时间: {elapsed_time:.2f} 秒, {elapsed_time/60:.2f} 分钟, {elapsed_time/3600:.2f} 小时")

# 将权重历史和学习率历史保存到文件
np.savetxt(f'{SAVE_DIR}/weight_history2last.txt', np.array(weight_history))
np.savetxt(f'{SAVE_DIR}/lr_history2last.txt', np.array(lr_history))
np.savetxt(f'{SAVE_DIR}/grad_norm_history2last.txt', np.array(grad_norm_history))

# 将各损失项的梯度范数保存到文件
np.savetxt(f'{SAVE_DIR}/grad_norm_l12last.txt', np.array(grad_norms_interior_1))
np.savetxt(f'{SAVE_DIR}/grad_norm_l22last.txt', np.array(grad_norms_interior_2))
np.savetxt(f'{SAVE_DIR}/grad_norm_l32last.txt', np.array(grad_norms_data_psi))
np.savetxt(f'{SAVE_DIR}/grad_norm_l42last.txt', np.array(grad_norms_data_phi))

# 将损失值列表保存到文件
np.savetxt(f'{SAVE_DIR}/losses_total2last.txt', losses_total)
np.savetxt(f'{SAVE_DIR}/losses_l12last.txt', losses_interior_1)
np.savetxt(f'{SAVE_DIR}/losses_l22last.txt', losses_interior_2)
np.savetxt(f'{SAVE_DIR}/losses_l32last.txt', losses_data_psi)
np.savetxt(f'{SAVE_DIR}/losses_l42last.txt', losses_data_phi)

# 绘制权重变化图
plt.figure(figsize=(10, 6))
weight_history_np = np.array(weight_history)
for i in range(len(clearer_labels)):
    plt.plot(range(epochs), weight_history_np[:, i], label=clearer_labels[i])
plt.xlabel('Epoch')
plt.ylabel('Weight Value')
plt.title(f'Adaptive Weight Changes')
plt.ticklabel_format(axis='x', style='sci', scilimits=(0,0))  # 设置x轴使用科学计数法
plt.legend(
    loc='upper right',
    bbox_to_anchor=(1.0, 1.0),
    fontsize=10,
    framealpha=0.8,
    edgecolor='none',
    ncol=2
)
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/weight2last.pdf', dpi=300, bbox_inches='tight')
plt.close()

# 绘制总梯度范数变化图
plt.figure(figsize=(10, 6))
plt.semilogy(range(epochs), grad_norm_history)
plt.xlabel('Epoch')
plt.ylabel('Gradient Norm')
plt.title(f'Total Gradient Norm (Sampling Rate: {DATA_SAMPLING_RATE*100:.1f}%)')
plt.ticklabel_format(axis='x', style='sci', scilimits=(0,0))  # 设置x轴使用科学计数法
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/gradient2last.pdf', dpi=300, bbox_inches='tight')
plt.close()

# 绘制各损失项梯度范数变化图 (去掉标记点，只保留线条)
plt.figure(figsize=(15, 10))

# 提取x和y坐标
epochs_l1, norms_l1 = zip(*grad_norms_interior_1)
epochs_l2, norms_l2 = zip(*grad_norms_interior_2)
epochs_l3, norms_l3 = zip(*grad_norms_data_psi)
epochs_l4, norms_l4 = zip(*grad_norms_data_phi)

# 绘制纯线条，不带标记点
plt.plot(epochs_l1, norms_l1, '-', label=clearer_labels[0])
plt.plot(epochs_l2, norms_l2, '-', label=clearer_labels[1])
plt.plot(epochs_l3, norms_l3, '-', label=clearer_labels[2])
plt.plot(epochs_l4, norms_l4, '-', label=clearer_labels[3])

plt.xlabel('Epoch')
plt.ylabel('Gradient Norm')
plt.title('Gradient Norms of Different Loss Terms')
plt.ticklabel_format(axis='x', style='sci', scilimits=(0,0))  # 设置x轴使用科学计数法
plt.legend(
    loc='upper right',
    bbox_to_anchor=(1.0, 1.0),
    fontsize=10,
    framealpha=0.8,
    edgecolor='none',
    ncol=2
)
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/individual_gradient2last.pdf', dpi=300, bbox_inches='tight')
plt.close()
# 绘制各损失项梯度范数变化图 (对数刻度，也去掉标记点)
plt.figure(figsize=(10, 6))
plt.yscale('log')

# 同样只使用线条
plt.plot(epochs_l1, norms_l1, '-', label=clearer_labels[0])
plt.plot(epochs_l2, norms_l2, '-', label=clearer_labels[1])
plt.plot(epochs_l3, norms_l3, '-', label=clearer_labels[2])
plt.plot(epochs_l4, norms_l4, '-', label=clearer_labels[3])

plt.xlabel('Epoch')
plt.ylabel('Gradient Norm')
plt.title('Gradient Norms of Different Loss Terms')
plt.ticklabel_format(axis='x', style='sci', scilimits=(0,0))  # 设置x轴使用科学计数法
plt.legend(
    loc='upper right',
    bbox_to_anchor=(1.0, 1.0),
    fontsize=10,
    framealpha=0.8,
    edgecolor='none',
    ncol=2
)
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/individual_log2last.pdf', dpi=300, bbox_inches='tight')
plt.close()

# 绘制学习率变化图 (使用黑色线条)
fig, ax = plt.subplots(figsize=(10, 6))  # 创建特定大小的图形
plt.plot(range(epochs), lr_history, 'k-')  # 绘制学习率历史曲线，使用黑色线条
plt.xlabel('Epoch')  # 设置x轴标签
plt.ylabel('Learning Rate')  # 设置y轴标签
plt.title('Cosine Annealing Learning Rate Schedule')  # 设置图表标题
plt.ticklabel_format(axis='x', style='sci', scilimits=(0,0))  # 设置x轴使用科学计数法
plt.ticklabel_format(axis='y', style='sci', scilimits=(0,0))  # 设置y轴使用科学计数法
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/learning_rate2last.pdf', dpi=300, bbox_inches='tight')  # 保存为高分辨率PNG文件
plt.close()


# 绘制损失变化图 (普通刻度)，并导出为 PDF
fig, ax = plt.subplots(figsize=(10, 6))

# 获取y轴最小刻度的实际值
ymin = min([loss for losses in [losses_interior_1, losses_interior_2, losses_data_psi, losses_data_phi] for loss in losses])
ymin = 0  # 强制从0开始，确保与x轴相交

# 绘制多条不同颜色和标签的损失曲线
ax.plot(range(epochs), losses_interior_1, 'b-', label=clearer_labels[0])
ax.plot(range(epochs), losses_interior_2, 'orange', label=clearer_labels[1])
ax.plot(range(epochs), losses_data_psi, 'yellow', label=clearer_labels[2])
ax.plot(range(epochs), losses_data_phi, 'cyan', label=clearer_labels[3])

# 设置y轴的范围，确保从0开始
ax.set_ylim(ymin, None)

# 设置x轴的范围，确保从0开始
ax.set_xlim(0, epochs-1)

# 添加标签和标题
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('Losses for Different Terms')

# 重要：不要使用set_position，这可能导致轴断开
# 而是确保四个边框都可见，并明确设置它们的界限

# 显示所有边框
for spine in ax.spines.values():
    spine.set_visible(True)

# 确保刻度只在底部和左侧
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')

# 设置边框的范围
ax.spines['bottom'].set_bounds(0, epochs-1)
ax.spines['left'].set_bounds(0, ax.get_ylim()[1])

# 确保刻度包含0
xt = [0]  # 从0开始
xt.extend([epochs//5, 2*epochs//5, 3*epochs//5, 4*epochs//5, epochs-1])  # 添加均匀分布的刻度
ax.set_xticks(xt)

# 计算合适的y轴刻度
ymax = ax.get_ylim()[1]
yticks = np.linspace(0, ymax, 7)  # 创建7个均匀分布的刻度点，从0开始
ax.set_yticks(yticks)

# 设置科学计数法格式
ax.ticklabel_format(axis='x', style='sci', scilimits=(0,0))

# 图例
ax.legend(
    loc='upper right',
    bbox_to_anchor=(1.0, 1.0),
    fontsize=8,
    framealpha=0.8,
    edgecolor='none',
    ncol=2
)

# 底部不留多余空白
ax.margins(y=0)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/loss2last.pdf', dpi=300, bbox_inches='tight')
plt.close()


# 绘制损失变化图 (对数刻度)，并导出为 PDF
fig, ax = plt.subplots(figsize=(10, 6))

# 获取实际的数据长度
actual_epochs = len(losses_interior_1)

# 使用指定的新颜色绘制多条损失曲线
ax.plot(range(actual_epochs), losses_interior_1, color='#8B4513', label='ψ Loss')  # 棕色
ax.plot(range(actual_epochs), losses_interior_2, color='#006400', label='φ Loss')  # 深绿色
ax.plot(range(actual_epochs), losses_data_psi, color='#00008B', label='Data ψ Loss')  # 深蓝色
ax.plot(range(actual_epochs), losses_data_phi, color='#FFD700', label='Data φ Loss')  # 黄色

# 设置y轴为对数刻度
ax.set_yscale('log')

# 设置y轴范围，上限设置为比10^-1大，留出一些空间
y_max = 10  # 设置为1，即10^0
y_min = 1e-11
ax.set_ylim(y_min, y_max)

# 设置x轴范围，确保包含所有训练轮次
ax.set_xlim(0, actual_epochs)  # 使用实际的数据长度

# 设置自定义y轴刻度
custom_yticks = [1e-11, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1e1]
ax.set_yticks(custom_yticks)
ax.set_yticklabels(['$10^{-11}$', '$10^{-9}$', '$10^{-7}$', '$10^{-5}$', '$10^{-3}$', '$10^{-1}$', '$10^{1}$'])

ax.set_xlabel('Epoch',  fontsize=18)
ax.set_ylabel('Loss', fontsize=18)
# 添加标签和标题


# 显示所有边框
for spine in ax.spines.values():
    spine.set_visible(True)

# 确保刻度只在底部和左侧
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')

# 设置边框的范围，确保边框与数据范围一致
ax.spines['bottom'].set_bounds(0, actual_epochs)
ax.spines['left'].set_bounds(y_min, y_max)
ax.tick_params(axis='both', labelsize=18)
# 设置精确的x轴刻度，确保包含所有整数值
if actual_epochs <= 20:  # 对于少量epoch，显示每一个epoch
    x_ticks = np.arange(0, actual_epochs + 1, 1)
else:  # 对于大量epoch，选择合适的间隔
    x_ticks = np.linspace(0, actual_epochs, 6, dtype=int)  # 创建11个点(0-10)均匀分布的刻度

ax.set_xticks(x_ticks)

# 为x轴也使用10的次方表示（当epoch数较大时）
if actual_epochs > 1000:  # 只有当epoch数较大时才使用科学计数法
    from matplotlib.ticker import FuncFormatter
    
    def scientific_formatter(x, pos):
    # 处理x=0或接近0的情况
        if x <= 0 or np.isclose(x, 0):
             return '0'
    # 转换为10的次方形式
        power = int(np.floor(np.log10(x)))
        if power == 0:
            return f'{int(x)}'
        return f'$10^{{{power}}}$'
    
    # 只应用于x轴，保留特定的刻度位置但改变标签格式
    formatter = FuncFormatter(scientific_formatter)
    ax.xaxis.set_major_formatter(formatter)
# 图例
ax.legend(
    loc='upper right',
    bbox_to_anchor=(1.0, 1.0),
    fontsize=14,
    framealpha=0.8,
    edgecolor='none',
    ncol=2
)

# 底部不留多余空白
ax.margins(y=0)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/loss_2.pdf', dpi=300, bbox_inches='tight')
plt.close()


# 真实值与预测值对比图 - 使用索引4-199范围内的t=50, 100, 150时刻
# 生成用于可视化的预测
X_star = torch.hstack((T.flatten()[:, None], X.flatten()[:, None]))
with torch.no_grad():  # 添加no_grad以提高效率
    psin1, phin = u(X_star)  # 获取预测结果

# 先将所有数据转换为numpy数组
psi_np = psi.cpu().detach().numpy() if torch.is_tensor(psi) else psi
phi_np = phi.cpu().detach().numpy() if torch.is_tensor(phi) else phi
psin1_np = psin1.cpu().detach().numpy() if torch.is_tensor(psin1) else psin1
phin_np = phin.cpu().detach().numpy() if torch.is_tensor(phin) else phin
X_np = X.cpu().detach().numpy() if torch.is_tensor(X) else X
T_np = T.cpu().detach().numpy() if torch.is_tensor(T) else T

# 打印数据形状
print("Data Shapes:")
print("psi_np shape:", psi_np.shape)
print("phi_np shape:", phi_np.shape)
print("psin1_np shape:", psin1_np.shape)
print("phin_np shape:", phin_np.shape)
print("X_np shape:", X_np.shape)
print("T_np shape:", T_np.shape)

# 重塑数据为时间-空间网格
nx = psi_np.shape[1]  # 空间点数量
nt = psi_np.shape[0]  # 时间点数量

# 重新整形预测结果到时空网格
psin1_grid = psin1_np.reshape(nt, nx)
phin_grid = phin_np.reshape(nt, nx)

# 选择索引41、101和141的时间点进行对比图绘制

# 选择索引41的时间点
t_idx_41 = 41  # 直接使用索引41
x_values = X_np[t_idx_41, :] if len(X_np.shape) > 1 else np.linspace(-1, 1, nx)
psi_values_t41 = psi_np[t_idx_41, :]
phi_values_t41 = phi_np[t_idx_41, :]
psin1_values_t41 = psin1_grid[t_idx_41, :]
phin_values_t41 = phin_grid[t_idx_41, :]

# ——— ψ 对比图 (索引 = 41) ———
fig, ax = plt.subplots(figsize=(10, 6))

# 曲线
ax.plot(x_values, psin1_values_t41, 'b-', linewidth=2, label='Prediction')
ax.plot(x_values, psi_values_t41, 'r--', linewidth=2, label='Numerical')
ax.axhline(1, color='gray', linestyle='--')

# 轴标签 & 标题
ax.set_xlabel(r'$\hat{x}$',  fontsize=16)
ax.set_ylabel(r'$\hat{\psi}_1$', fontsize=16)

# ❶ 坐标轴范围与刻度
ax.set_xlim(-1.0, 1.0)
ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])

ax.set_ylim(0, 1.05)                     # 1.05 留一点空白
ax.set_yticks([0, .2, .4, .6, .8, 1.0])  # 1.0 以下打刻度

# ❷ 四条边框全部显示，但只在左/下放刻度 → 左下角重合
for spine in ax.spines.values():
    spine.set_visible(True)
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')

# ❸ 调整刻度字号
ax.tick_params(axis='both', labelsize=14)

# ❹ 图例与 ψ–t 图对齐
ax.legend(loc='lower right',
          bbox_to_anchor=(1.0, 0.1),
          fontsize=14,
          framealpha=0.8,
          edgecolor='none')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/psin2_l41.pdf', dpi=300, bbox_inches='tight')
plt.close()

# ── φ 对比图 (索引 = 41) ───────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))

# 曲线
ax.plot(x_values, phin_values_t41, 'b-', linewidth=2, label='Prediction')
ax.plot(x_values, phi_values_t41, 'r--', linewidth=2, label='Numerical')

# 参考线 y = 0
ax.axhline(0, color='gray', linestyle='--')

# 标签与标题
ax.set_xlabel(r'$\hat{x}$', fontsize=16)
ax.set_ylabel(r'$\hat{\phi}_1$', fontsize=16)


# ── 保留四条脊 ─────────────────────────────────────────────
for spine in ax.spines.values():
    spine.set_visible(True)    # ← 这里四条都设为 True

# 只在左/下侧放刻度，脊仍然可见
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')

ax.tick_params(axis='both', labelsize=14)
# ❶ 坐标轴范围与刻度
ax.set_xlim(-1.0, 1.0)
ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])

ax.set_ylim(-0.04, 0.04)                     
ax.set_yticks([-0.04, -0.02, 0, 0.02, 0.04])  
# 图例
ax.legend(
    loc='lower right',
    bbox_to_anchor=(1.0, 0.1),
    fontsize=14,
    framealpha=0.8,
    edgecolor='none'
)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/phin2_l41.pdf', dpi=300, bbox_inches='tight')
plt.close()

# 选择索引101的时间点
t_idx_101 = 101  # 直接使用索引101
x_values = X_np[t_idx_101, :] if len(X_np.shape) > 1 else np.linspace(-1, 1, nx)
psi_values_t101 = psi_np[t_idx_101, :]
phi_values_t101 = phi_np[t_idx_101, :]
psin1_values_t101 = psin1_grid[t_idx_101, :]
phin_values_t101 = phin_grid[t_idx_101, :]

# ——— ψ 对比图 (索引 = 101) ———
fig, ax = plt.subplots(figsize=(10, 6))

# 曲线
ax.plot(x_values, psin1_values_t101, 'b-', linewidth=2, label='Prediction')
ax.plot(x_values, psi_values_t101, 'r--', linewidth=2, label='Numerical')
ax.axhline(1, color='gray', linestyle='--')

# 轴标签 & 标题
ax.set_xlabel(r'$\hat{x}$',  fontsize=16)
ax.set_ylabel(r'$\hat{\psi}_1$', fontsize=16)

# ❶ 坐标轴范围与刻度
ax.set_xlim(-1.0, 1.0)
ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])

ax.set_ylim(0, 1.05)                     # 1.05 留一点空白
ax.set_yticks([0, .2, .4, .6, .8, 1.0])  # 1.0 以下打刻度

# ❷ 四条边框全部显示，但只在左/下放刻度 → 左下角重合
for spine in ax.spines.values():
    spine.set_visible(True)
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')

# ❸ 调整刻度字号
ax.tick_params(axis='both', labelsize=14)

# ❹ 图例与 ψ–t 图对齐
ax.legend(loc='lower right',
          bbox_to_anchor=(1.0, 0.1),
          fontsize=14,
          framealpha=0.8,
          edgecolor='none')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/psin2_l101.pdf', dpi=300, bbox_inches='tight')
plt.close()

# ── φ 对比图 (索引 = 101) ───────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))

# 曲线
ax.plot(x_values, phin_values_t101, 'b-', linewidth=2, label='Prediction')
ax.plot(x_values, phi_values_t101, 'r--', linewidth=2, label='Numerical')

# 参考线 y = 0
ax.axhline(0, color='gray', linestyle='--')

# 标签与标题
ax.set_xlabel(r'$\hat{x}$', fontsize=16)
ax.set_ylabel(r'$\hat{\phi}_1$', fontsize=16)


# ── 保留四条脊 ─────────────────────────────────────────────
for spine in ax.spines.values():
    spine.set_visible(True)    # ← 这里四条都设为 True

# 只在左/下侧放刻度，脊仍然可见
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')
ax.tick_params(axis='both', labelsize=14)

# ❶ 坐标轴范围与刻度
ax.set_xlim(-1.0, 1.0)
ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])

ax.set_ylim(-0.04, 0.04)                     
ax.set_yticks([-0.04, -0.02, 0, 0.02, 0.04])  
# 图例
ax.legend(
    loc='lower right',
    bbox_to_anchor=(1.0, 0.1),
    fontsize=14,
    framealpha=0.8,
    edgecolor='none'
)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/phin2_l101.pdf', dpi=300, bbox_inches='tight')
plt.close()

# 选择索引141的时间点
t_idx_141 = 141  # 直接使用索引141
x_values = X_np[t_idx_141, :] if len(X_np.shape) > 1 else np.linspace(-1, 1, nx)
psi_values_t141 = psi_np[t_idx_141, :]
phi_values_t141 = phi_np[t_idx_141, :]
psin1_values_t141 = psin1_grid[t_idx_141, :]
phin_values_t141 = phin_grid[t_idx_141, :]

# ——— ψ 对比图 (索引 = 141) ———
fig, ax = plt.subplots(figsize=(10, 6))

# 曲线
ax.plot(x_values, psin1_values_t141, 'b-', linewidth=2, label='Prediction')
ax.plot(x_values, psi_values_t141, 'r--', linewidth=2, label='Numerical')
ax.axhline(1, color='gray', linestyle='--')

# 轴标签 & 标题
ax.set_xlabel(r'$\hat{x}$',  fontsize=16)
ax.set_ylabel(r'$\hat{\psi}_1$', fontsize=16)

# ❶ 坐标轴范围与刻度
ax.set_xlim(-1.0, 1.0)
ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])

ax.set_ylim(0, 1.05)                     # 1.05 留一点空白
ax.set_yticks([0, .2, .4, .6, .8, 1.0])  # 1.0 以下打刻度

# ❷ 四条边框全部显示，但只在左/下放刻度 → 左下角重合
for spine in ax.spines.values():
    spine.set_visible(True)
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')

# ❸ 调整刻度字号
ax.tick_params(axis='both', labelsize=14)

# ❹ 图例与 ψ–t 图对齐
ax.legend(loc='lower right',
          bbox_to_anchor=(1.0, 0.1),
          fontsize=14,
          framealpha=0.8,
          edgecolor='none')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/psin2_l141.pdf', dpi=300, bbox_inches='tight')
plt.close()

# ── φ 对比图 (索引 = 141) ───────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))

# 曲线
ax.plot(x_values, phin_values_t141, 'b-', linewidth=2, label='Prediction')
ax.plot(x_values, phi_values_t141, 'r--', linewidth=2, label='Numerical')

# 参考线 y = 0
ax.axhline(0, color='gray', linestyle='--')

# 标签与标题
ax.set_xlabel(r'$\hat{x}$', fontsize=16)
ax.set_ylabel(r'$\hat{\phi}_1$', fontsize=16)

# ── 保留四条脊 ─────────────────────────────────────────────
for spine in ax.spines.values():
    spine.set_visible(True)    # ← 这里四条都设为 True

# 只在左/下侧放刻度，脊仍然可见
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')
ax.tick_params(axis='both', labelsize=14)

# ❶ 坐标轴范围与刻度
ax.set_xlim(-1.0, 1.0)
ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])

ax.set_ylim(-0.04, 0.04)                     
ax.set_yticks([-0.04, -0.02, 0, 0.02, 0.04])  
# 图例
ax.legend(
    loc='lower right',
    bbox_to_anchor=(1.0, 0.1),
    fontsize=14,
    framealpha=0.8,
    edgecolor='none'
)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/phin2_l141.pdf', dpi=300, bbox_inches='tight')
plt.close()

# ========== 修改的PSI随时间变化图 ==========
# 提取x=0处的索引
x_values = x.flatten()
x0_idx = np.abs(x_values).argmin()  # 找到最接近x=0的索引

# 提取真实数据在x=0处随时间的变化
psi_x0_true = psi_np[:, x0_idx]

# 使用时间索引作为横坐标（0到200）
time_axis = np.arange(psi_np.shape[0])  # 0, 1, 2, ..., 195

# 生成预测值
normalized_time = t.flatten()
t_for_pred = torch.tensor(normalized_time, dtype=torch.float32).reshape(-1, 1).to(device)
x0_tensor = torch.zeros_like(t_for_pred).to(device)
x0_input = torch.cat([t_for_pred, x0_tensor], dim=1)

with torch.no_grad():
    psi_x0_pred, _ = u(x0_input)

psi_x0_pred = psi_x0_pred.cpu().numpy().flatten()

# 画图 - 修改坐标范围和图例
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(time_axis, psi_x0_pred, 'b-', lw=2, label='Predicted solution')
ax.plot(time_axis, psi_x0_true, 'r--', lw=2, label='Numerical solution')

# 修改坐标范围
ax.set_xlim(0, 200)
ax.set_xticks([0, 50, 100, 150, 200])
ax.set_ylim(0, 0.5)
ax.set_yticks(np.linspace(0, 0.5, 6))

for spine in ax.spines.values():
    spine.set_visible(True)
ax.tick_params(axis='both', labelsize=16)
ax.set_xlabel(r'$\hat{t}$', fontsize=18)
ax.set_ylabel(r'$\hat{\psi}_{s}$', fontsize=18)
ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.1), fontsize=14, framealpha=0.8, edgecolor='none')
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/psi_x2time.pdf', dpi=300, bbox_inches='tight')
plt.close()

# 计算误差 - 确保在同一设备上进行计算
psin1_reshape = psin1.reshape(psi.shape).to(device)  # 确保在同一设备上
phin_reshape = phin.reshape(phi.shape).to(device)    # 确保在同一设备上

# 计算相对误差
relative_error_psi = torch.norm(psi - psin1_reshape, 2).item() / torch.norm(psi, 2).item()
print('Relative Error psi: %e' % (relative_error_psi))

# 计算平均绝对误差
mean_abs_error_psi = torch.mean(torch.abs(psi - psin1_reshape)).item()
print('Mean Absolute Error psi: %e' % (mean_abs_error_psi))

# 计算phi的误差
relative_error_phi = torch.norm(phi - phin_reshape, 2).item() / torch.norm(phi, 2).item()
print('Relative Error phi: %e' % (relative_error_phi))

mean_abs_error_phi = torch.mean(torch.abs(phi - phin_reshape)).item()
print('Mean Absolute Error phi: %e' % (mean_abs_error_phi))

# 保存损失历史数据（与第一个代码文件名保持一致）
np.savetxt(f'{SAVE_DIR}/losses_total.txt', losses_total)
np.savetxt(f'{SAVE_DIR}/losses_interior_1.txt', losses_interior_1)
np.savetxt(f'{SAVE_DIR}/losses_interior_2.txt', losses_interior_2)
np.savetxt(f'{SAVE_DIR}/losses_data_psi.txt', losses_data_psi)
np.savetxt(f'{SAVE_DIR}/losses_data_phi.txt', losses_data_phi)

# 保存学习率历史（与第一个代码文件名保持一致）
np.savetxt(f'{SAVE_DIR}/lr_history.txt', lr_history)

# 保存权重历史（与第一个代码文件名保持一致）
np.savetxt(f'{SAVE_DIR}/weight_history.txt', np.array(weight_history))

# 保存总梯度范数历史（与第一个代码文件名保持一致）
np.savetxt(f'{SAVE_DIR}/grad_norm_history.txt', np.array(grad_norm_history))

# 保存各损失项的梯度范数（与第一个代码文件名保持一致）
np.savetxt(f'{SAVE_DIR}/grad_norm_l1.txt', np.array(grad_norms_interior_1))
np.savetxt(f'{SAVE_DIR}/grad_norm_l2.txt', np.array(grad_norms_interior_2))
np.savetxt(f'{SAVE_DIR}/grad_norm_l3.txt', np.array(grad_norms_data_psi))
np.savetxt(f'{SAVE_DIR}/grad_norm_l4.txt', np.array(grad_norms_data_phi))

# ============================================================================
# 额外添加：保存更多训练参数和配置信息
# ============================================================================

# 保存训练配置参数
config_data = {
    'epochs': epochs,
    'learning_rate_initial': 6e-4,
    'learning_rate_min': 3e-7,
    'time_start_index': TIME_START_INDEX,
    'time_end_index': TIME_END_INDEX,
    'data_sampling_rate': DATA_SAMPLING_RATE,
    'cosine_annealing_T_max': 80000,
    'optimizer': 'SOAP',
    'betas': [0.95, 0.95],
    'weight_decay': 0.01,
    'precondition_frequency': 10,
    'initial_weights': initial_weights,
    'adaptive_weights_alpha': 0.2
}

# 将配置信息保存为可读的文本格式
with open(f'{SAVE_DIR}/training_config.txt', 'w') as f:
    f.write("Training Configuration Parameters\n")
    f.write("="*50 + "\n")
    for key, value in config_data.items():
        f.write(f"{key}: {value}\n")
    
    f.write("\nFinal Training Results\n")
    f.write("="*30 + "\n")
    f.write(f"Final Total Loss: {losses_total[-1]:.6e}\n")
    f.write(f"Final Psi PDE Loss: {losses_interior_1[-1]:.6e}\n")
    f.write(f"Final Phi PDE Loss: {losses_interior_2[-1]:.6e}\n")
    f.write(f"Final Psi Data Loss: {losses_data_psi[-1]:.6e}\n")
    f.write(f"Final Phi Data Loss: {losses_data_phi[-1]:.6e}\n")
    f.write(f"Final Weights: {adaptive_weights.get_weights()}\n")

# 保存误差统计信息
error_stats = {
    'relative_error_psi': relative_error_psi,
    'mean_abs_error_psi': mean_abs_error_psi,
    'relative_error_phi': relative_error_phi,
    'mean_abs_error_phi': mean_abs_error_phi
}

with open(f'{SAVE_DIR}/error_statistics.txt', 'w') as f:
    f.write("Error Statistics\n")
    f.write("="*30 + "\n")
    f.write(f"Relative Error psi: {relative_error_psi:.6e}\n")
    f.write(f"Mean Absolute Error psi: {mean_abs_error_psi:.6e}\n")
    f.write(f"Relative Error phi: {relative_error_phi:.6e}\n")
    f.write(f"Mean Absolute Error phi: {mean_abs_error_phi:.6e}\n")

# ============================================================================
# 添加MATLAB数据保存功能（类似第一个代码）
# ============================================================================
scipy.io.savemat(f'{SAVE_DIR}/plot_data_basic.mat', {
    'x': x.flatten(),
    't': t.flatten(),
    'X_grid': X_np,
    'T_grid': T_np,
    'psi_true': psi_np,
    'phi_true': phi_np,
    'psi_pred': psin1_np.reshape(psi_np.shape),
    'phi_pred': phin_np.reshape(phi_np.shape),
    'epochs_array': np.arange(epochs),
    'losses_total': np.array(losses_total),
    'losses_interior_1': np.array(losses_interior_1),
    'losses_interior_2': np.array(losses_interior_2),
    'losses_data_psi': np.array(losses_data_psi),
    'losses_data_phi': np.array(losses_data_phi),
    'lr_history': np.array(lr_history),
    'weight_history': np.array(weight_history),
    'grad_norm_history': np.array(grad_norm_history),
    'clearer_labels': clearer_labels
})

# 保存采样数据信息 - 修复版本：添加 .detach()
T_sampled_np = T_sampled.detach().cpu().numpy().flatten()
X_sampled_np = X_sampled.detach().cpu().numpy().flatten()

# 计算采样点的时间索引映射
t_min = np.min(T_sampled_np)
t_max = np.max(T_sampled_np)
T_indices_sampled = TIME_START_INDEX + (TIME_END_INDEX - TIME_START_INDEX) * (T_sampled_np - t_min) / (t_max - t_min)

scipy.io.savemat(f'{SAVE_DIR}/plot_data_sampling.mat', {
    'X_sampled': X_sampled_np,
    'T_sampled': T_sampled_np,
    'T_indices_sampled': T_indices_sampled,
    'sampling_rate': DATA_SAMPLING_RATE,
    'time_start_index': TIME_START_INDEX,
    'time_end_index': TIME_END_INDEX
})

# 保存特定时间点的对比数据
time_indices = [41, 101, 141]
nx = psi_np.shape[1]
nt = psi_np.shape[0]
psin1_grid = psin1_np.reshape(nt, nx)
phin_grid = phin_np.reshape(nt, nx)

comparison_data = {}
for t_idx in time_indices:
    x_values = X_np[t_idx, :] if len(X_np.shape) > 1 else np.linspace(-1, 1, nx)
    
    comparison_data[f't{t_idx}_x'] = x_values
    comparison_data[f't{t_idx}_psi_true'] = psi_np[t_idx, :]
    comparison_data[f't{t_idx}_psi_pred'] = psin1_grid[t_idx, :]
    comparison_data[f't{t_idx}_phi_true'] = phi_np[t_idx, :]
    comparison_data[f't{t_idx}_phi_pred'] = phin_grid[t_idx, :]

scipy.io.savemat(f'{SAVE_DIR}/plot_data_time_comparison.mat', comparison_data)

# 保存x=0处psi随时间变化的数据
x_values = x.flatten()
x0_idx = np.abs(x_values).argmin()
psi_x0_true = psi_np[:, x0_idx]
normalized_time = t.flatten()

t_for_pred = torch.tensor(normalized_time, dtype=torch.float32).reshape(-1, 1).to(device)
x0_tensor = torch.zeros_like(t_for_pred).to(device)
x0_input = torch.cat([t_for_pred, x0_tensor], dim=1)

with torch.no_grad():
    psi_x0_pred, _ = u(x0_input)

psi_x0_pred = psi_x0_pred.cpu().numpy().flatten()

scipy.io.savemat(f'{SAVE_DIR}/plot_data_psi_x0_time.mat', {
    'time': normalized_time,
    'psi_x0_true': psi_x0_true,
    'psi_x0_pred': psi_x0_pred
})

# ============================================================================
# 修改后的误差热力图（使用统一标尺 PSI_VMAX=0.002, PHI_VMAX=0.0035）
# ============================================================================

print("\n" + "="*60)
print("生成误差热力图...")
print("="*60)

# 计算误差网格
psi_error_grid = np.abs(psi_np - psin1_grid)
phi_error_grid = np.abs(phi_np - phin_grid)

# 获取时间轴（使用原始时间步索引，从TIME_START_INDEX到TIME_END_INDEX）
time_steps = np.arange(TIME_START_INDEX, TIME_END_INDEX + 1)
x_values = x.flatten()

print(f"误差网格形状: psi_error: {psi_error_grid.shape}, phi_error: {phi_error_grid.shape}")
print(f"时间步范围: {time_steps[0]} 到 {time_steps[-1]}")
print(f"空间点数: {len(x_values)}")

# 选择要显示的时间步（每10步显示一个，总共约20个时间步）
step_interval = max(1, (len(time_steps) - 1) // 20)
display_indices = np.arange(0, len(time_steps), step_interval)
display_time_steps = time_steps[display_indices]

print(f"显示的时间步数: {len(display_time_steps)}")

# 提取用于热力图的数据
psi_error_subset = psi_error_grid[display_indices, :]
phi_error_subset = phi_error_grid[display_indices, :]

# ===== 使用统一的固定标尺上限 =====
PSI_VMAX = 0.002   # 2e-3
PHI_VMAX = 0.0035  # 3.5e-3

print(f"\nψ误差统计:")
print(f"  最小值: {np.min(psi_error_subset):.6e}")
print(f"  最大值: {np.max(psi_error_subset):.6e}")
print(f"  平均值: {np.mean(psi_error_subset):.6e}")
print(f"  统一上限: {PSI_VMAX:.4f}")

print(f"\nφ误差统计:")
print(f"  最小值: {np.min(phi_error_subset):.6e}")
print(f"  最大值: {np.max(phi_error_subset):.6e}")
print(f"  平均值: {np.mean(phi_error_subset):.6e}")
print(f"  统一上限: {PHI_VMAX:.4f}")

# ===== 科学计数法格式化函数 =====
def scientific_format(x, pos):
    if x == 0:
        return '0'
    return f'{x:.1e}'

# ===== ψ误差热力图（精简版）=====
fig, ax = plt.subplots(figsize=(12, 6))

im = ax.imshow(psi_error_subset, aspect='auto', cmap='viridis',
               extent=[x_values[0], x_values[-1], len(display_indices)-0.5, -0.5],
               vmin=0, vmax=PSI_VMAX,
               interpolation='bilinear')

# 精简标题和轴标签
ax.set_title(r'$\hat{\psi}_1$', fontsize=16, fontweight='bold')
ax.set_xlabel(r'$\hat{x}$', fontsize=14)
ax.set_ylabel(r'$t$', fontsize=14)

# y轴只显示0, 50, 100, 150, 200
y_positions = np.linspace(0, len(display_indices)-1, 5)
ax.set_yticks(y_positions)
ax.set_yticklabels(['0', '50', '100', '150', '200'], fontsize=12)

# x轴刻度
ax.set_xticks(np.linspace(-1, 1, 5))
ax.set_xticklabels([f'{-1.0:.1f}', f'{-0.5:.1f}', f'{0.0:.1f}', f'{0.5:.1f}', f'{1.0:.1f}'], fontsize=12)

# 使用科学计数法显示colorbar
cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02, format=FuncFormatter(scientific_format))
cbar.ax.tick_params(labelsize=12)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/psi_error_heatmap.pdf', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("已保存: psi_error_heatmap.pdf")

# ===== φ误差热力图（精简版）=====
fig, ax = plt.subplots(figsize=(12, 6))

im = ax.imshow(phi_error_subset, aspect='auto', cmap='viridis',
               extent=[x_values[0], x_values[-1], len(display_indices)-0.5, -0.5],
               vmin=0, vmax=PHI_VMAX,
               interpolation='bilinear')

# 精简标题和轴标签
ax.set_title(r'$\hat{\phi}_1$', fontsize=16, fontweight='bold')
ax.set_xlabel(r'$\hat{x}$', fontsize=14)
ax.set_ylabel(r'$t$', fontsize=14)

# y轴只显示0, 50, 100, 150, 200
y_positions = np.linspace(0, len(display_indices)-1, 5)
ax.set_yticks(y_positions)
ax.set_yticklabels(['0', '50', '100', '150', '200'], fontsize=12)

# x轴刻度
ax.set_xticks(np.linspace(-1, 1, 5))
ax.set_xticklabels([f'{-1.0:.1f}', f'{-0.5:.1f}', f'{0.0:.1f}', f'{0.5:.1f}', f'{1.0:.1f}'], fontsize=12)

# 使用科学计数法显示colorbar
cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02, format=FuncFormatter(scientific_format))
cbar.ax.tick_params(labelsize=12)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/phi_error_heatmap.pdf', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("已保存: phi_error_heatmap.pdf")

# ===== 组合热力图 (ψ和φ并排) =====
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# ψ误差
im1 = ax1.imshow(psi_error_subset, aspect='auto', cmap='viridis',
                 extent=[x_values[0], x_values[-1], len(display_indices)-0.5, -0.5],
                 vmin=0, vmax=PSI_VMAX,
                 interpolation='bilinear')
ax1.set_title(r'$\hat{\psi}_1$', fontsize=16, fontweight='bold')
ax1.set_xlabel(r'$\hat{x}$', fontsize=14)
ax1.set_ylabel(r'$t$', fontsize=14)

# y轴只显示0, 50, 100, 150, 200
y_positions = np.linspace(0, len(display_indices)-1, 5)
ax1.set_yticks(y_positions)
ax1.set_yticklabels(['0', '50', '100', '150', '200'], fontsize=12)
ax1.set_xticks(np.linspace(-1, 1, 5))
ax1.set_xticklabels([f'{-1.0:.1f}', f'{-0.5:.1f}', f'{0.0:.1f}', f'{0.5:.1f}', f'{1.0:.1f}'], fontsize=12)
cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8, pad=0.02, format=FuncFormatter(scientific_format))
cbar1.ax.tick_params(labelsize=11)

# φ误差
im2 = ax2.imshow(phi_error_subset, aspect='auto', cmap='viridis',
                 extent=[x_values[0], x_values[-1], len(display_indices)-0.5, -0.5],
                 vmin=0, vmax=PHI_VMAX,
                 interpolation='bilinear')
ax2.set_title(r'$\hat{\phi}_1$', fontsize=16, fontweight='bold')
ax2.set_xlabel(r'$\hat{x}$', fontsize=14)
ax2.set_ylabel(r'$t$', fontsize=14)

ax2.set_yticks(y_positions)
ax2.set_yticklabels(['0', '50', '100', '150', '200'], fontsize=12)
ax2.set_xticks(np.linspace(-1, 1, 5))
ax2.set_xticklabels([f'{-1.0:.1f}', f'{-0.5:.1f}', f'{0.0:.1f}', f'{0.5:.1f}', f'{1.0:.1f}'], fontsize=12)
cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8, pad=0.02, format=FuncFormatter(scientific_format))
cbar2.ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/combined_error_heatmap.pdf', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("已保存: combined_error_heatmap.pdf")

# ===== 统计误差随时间的变化 =====
mean_psi_error = np.mean(psi_error_grid, axis=1)
mean_phi_error = np.mean(phi_error_grid, axis=1)
max_psi_error = np.max(psi_error_grid, axis=1)
max_phi_error = np.max(phi_error_grid, axis=1)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

ax1.plot(time_steps, mean_psi_error, 'b-', lw=2, label='Mean Error')
ax1.plot(time_steps, max_psi_error, 'r--', lw=2, label='Max Error', alpha=0.7)
ax1.set_xlabel('Time Step', fontsize=14)
ax1.set_ylabel('Absolute Error', fontsize=14)
ax1.set_title(r'$\hat{\psi}_1$ Error vs Time', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(time_steps, mean_phi_error, 'b-', lw=2, label='Mean Error')
ax2.plot(time_steps, max_phi_error, 'r--', lw=2, label='Max Error', alpha=0.7)
ax2.set_xlabel('Time Step', fontsize=14)
ax2.set_ylabel('Absolute Error', fontsize=14)
ax2.set_title(r'$\hat{\phi}_1$ Error vs Time', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/error_vs_time.pdf', dpi=300, bbox_inches='tight')
plt.close()
print("已保存: error_vs_time.pdf")

# ===== 保存误差数据到MATLAB文件 =====
scipy.io.savemat(f'{SAVE_DIR}/error_data.mat', {
    'time_steps': time_steps,
    'x_values': x_values,
    'psi_error_grid': psi_error_grid,
    'phi_error_grid': phi_error_grid,
    'mean_psi_error': mean_psi_error,
    'mean_phi_error': mean_phi_error,
    'max_psi_error': max_psi_error,
    'max_phi_error': max_phi_error,
    'psi_vmax': PSI_VMAX,
    'phi_vmax': PHI_VMAX,
    'psi_pred': psin1_grid,
    'phi_pred': phin_grid,
    'psi_true': psi_np,
    'phi_true': phi_np
})
print("已保存: error_data.mat")

print("="*60)
print("所有数据文件已保存完成！")
print("="*60)
print("保存的txt文件：")
print("- losses_total.txt")
print("- losses_interior_1.txt") 
print("- losses_interior_2.txt")
print("- losses_data_psi.txt")
print("- losses_data_phi.txt")
print("- lr_history.txt")
print("- weight_history.txt")
print("- grad_norm_history.txt")
print("- grad_norm_l1.txt ~ grad_norm_l4.txt")
print("- training_config.txt")
print("- error_statistics.txt")
print("\n保存的mat文件：")
print("- plot_data_basic.mat")
print("- plot_data_sampling.mat") 
print("- plot_data_time_comparison.mat")
print("- plot_data_psi_x0_time.mat")
print("- error_data.mat")
print("\n热力图图片（使用统一标尺 PSI_VMAX=0.002, PHI_VMAX=0.0035）：")
print("- psi_error_heatmap.pdf (精简版)")
print("- phi_error_heatmap.pdf (精简版)")
print("- combined_error_heatmap.pdf (精简版)")
print("- error_vs_time.pdf")
print("="*60)

# 输出总训练时间
end_time = time.time()
total_time = end_time - start_time
print("训练完成！")
print(f"总训练时间: {total_time:.2f} 秒, {total_time/60:.2f} 分钟, {total_time/3600:.2f} 小时")
print(f"处理的时间范围: 索引 {TIME_START_INDEX} 到 {TIME_END_INDEX}")
print(f"数据采样率: {DATA_SAMPLING_RATE*100:.1f}%")
print(f"所有结果已保存至文件夹: {SAVE_DIR}")