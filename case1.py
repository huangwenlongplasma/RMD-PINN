import numpy as np
import scipy
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
import torch.optim.lr_scheduler as lr_scheduler
from scipy.interpolate import griddata
import os

# 创建保存目录
SAVE_DIR = 'adam1'
os.makedirs(SAVE_DIR, exist_ok=True)

# 设置时间范围限制
TIME_START_INDEX = 4    # 开始时间索引
TIME_END_INDEX = 199    # 结束时间索引

# 数据采样率（2%采样率）
DATA_SAMPLING_RATE = 0.02

epochs = 100000  # 训练代数
h = 10000  # 画图网格密度
N = 10000  # 内点配置点数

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
dtype = torch.float32

# 固定随机种子以确保可重复性
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# 加载和采样数据 - 与其他代码完全一致的数据处理逻辑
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
        t_min = np.min(T_sampled)
        t_max = np.max(T_sampled)

        def map_to_index(t):
            return TIME_START_INDEX + (TIME_END_INDEX - TIME_START_INDEX) * (t - t_min) / (t_max - t_min)

        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111)

        T_indices = map_to_index(T_sampled)

        ax.scatter(X_sampled, T_indices, s=1, alpha=0.5, color='red')
        ax.set_xlabel('x',fontsize=14)
        ax.set_ylabel('t',fontsize=14)
        ax.set_title(f'Sampling Points ({DATA_SAMPLING_RATE*100:.1f}%)')
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(0, 200)

        y_ticks = [0, 50, 100, 150, 200]
        ax.set_yticks(y_ticks)
        x_ticks = [-1.0, -0.5, 0.0, 0.5, 1.0]
        ax.set_xticks(x_ticks)

        for spine in ax.spines.values():
            spine.set_visible(True)

        ax.xaxis.set_ticks_position('bottom')
        ax.yaxis.set_ticks_position('left')
        ax.spines['left'].set_bounds(0, 200)
        ax.spines['right'].set_bounds(0, 200)
        ax.spines['bottom'].set_bounds(-1.0, 1.0)
        ax.spines['top'].set_bounds(-1.0, 1.0)

        plt.subplots_adjust(left=0.15, right=0.95, bottom=0.1, top=0.85)
        ax.tick_params(axis='both', labelsize=12)

        plt.savefig(f'{SAVE_DIR}/sampling_distribution_{DATA_SAMPLING_RATE:.2f}.png',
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
    exit(1)

print("数据加载成功")
print(f"psi shape: {psi.shape}")
print(f"phi shape: {phi.shape}")
print(f"X shape: {X.shape}")
print(f"T shape: {T.shape}")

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

def data_psi():
    # 使用采样数据
    return X_sampled.requires_grad_(True), T_sampled.requires_grad_(True), psi_sampled

def data_phi():
    # 使用采样数据
    return X_sampled.requires_grad_(True), T_sampled.requires_grad_(True), phi_sampled

# Neural Network
class PINN(torch.nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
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
        shared_features = self.shared_net(x)
        psin1 = self.output_net1(shared_features)
        phin = self.output_net2(shared_features)
        return psin1, phin

complex_mse_loss = torch.nn.MSELoss().to(device)
u = PINN().to(device)
opt = torch.optim.Adam(params=u.parameters(), lr=3e-4)
scheduler = lr_scheduler.StepLR(opt, step_size=5000, gamma=0.9)

def gradients(u, x, order=1):
    if order == 1:
        return torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                                   create_graph=True,
                                   only_inputs=True, )[0]
    else:
        return gradients(gradients(u, x), x, order=order - 1)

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

def l_data_psi(u):
    X, T, cond = data_psi()
    X_star = torch.cat([T, X], dim=1)
    psin1, phin = u(X_star)
    return complex_mse_loss(psin1, cond)

def l_data_phi(u):
    X, T, cond = data_phi()
    X_star = torch.cat([T, X], dim=1)
    psin1, phin = u(X_star)
    return complex_mse_loss(phin, cond)

# 定义总损失函数
def compute_total_loss():
    l1 = l_interior_1(u)
    l2 = l_interior_2(u)
    l3 = l_data_psi(u)
    l4 = l_data_phi(u)
    return l1 + l2 + l3 + l4, l1, l2, l3, l4

# Training
losses_total = []
losses_interior_1 = []
losses_interior_2 = []
losses_data_psi = []
losses_data_phi = []

start_time = time.time()
print("开始训练...")
print(f"使用 Adam 优化器训练 {epochs} 轮")

for i in range(epochs):
    opt.zero_grad()
    
    # 计算4个损失项
    l, l1, l2, l3, l4 = compute_total_loss()
    
    l.backward()
    opt.step()
    scheduler.step()
    
    # 记录损失
    losses_total.append(l.item())
    losses_interior_1.append(l1.item())
    losses_interior_2.append(l2.item())
    losses_data_psi.append(l3.item())
    losses_data_phi.append(l4.item())
    
    if i % 100 == 0:
        print(f"Epoch {i}: Total Loss: {l.item():.6f}")
        print(f"  l1 (Interior 1)= {l1.item():.6f}")
        print(f"  l2 (Interior 2)= {l2.item():.6f}")
        print(f"  l3 (Data psi)= {l3.item():.6f}")
        print(f"  l4 (Data phi)= {l4.item():.6f}")

print(f"\nAdam 训练完成！最终损失: {losses_total[-1]:.6f}")

# 将损失值列表保存到文件 - 修正文件名
np.savetxt(f'{SAVE_DIR}/losses_total.txt', losses_total)
np.savetxt(f'{SAVE_DIR}/losses_interior_1.txt', losses_interior_1)
np.savetxt(f'{SAVE_DIR}/losses_interior_2.txt', losses_interior_2)
np.savetxt(f'{SAVE_DIR}/losses_data_psi.txt', losses_data_psi)
np.savetxt(f'{SAVE_DIR}/losses_data_phi.txt', losses_data_phi)

# 绘制损失变化图
plt.figure(figsize=(10, 5))
plt.yscale('log')
plt.plot(range(epochs), losses_interior_1, label='Interior 1 Loss')
plt.plot(range(epochs), losses_interior_2, label='Interior 2 Loss')
plt.plot(range(epochs), losses_data_psi, label='Data psi Loss')
plt.plot(range(epochs), losses_data_phi, label='Data phi Loss')
plt.plot(range(epochs), losses_total, label='Total Loss', linewidth=2, color='black')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Losses for Different Terms (Adam Optimizer)')
plt.legend()
plt.grid()
plt.savefig(f'{SAVE_DIR}/loss.png')
plt.close()

# 计算误差
X_star1 = torch.hstack((T.flatten()[:, None], X.flatten()[:, None]))
with torch.no_grad():
    psin1, phin = u(X_star1)

# 转换为numpy数组
psi_np = psi.cpu().detach().numpy()
phi_np = phi.cpu().detach().numpy()
psin1_np = psin1.cpu().detach().numpy()
phin_np = phin.cpu().detach().numpy()
X_np = X.cpu().detach().numpy()
T_np = T.cpu().detach().numpy()

print('Error psiu: %e' % (np.linalg.norm(psi_np.flatten() - psin1_np.flatten(), 2) / np.linalg.norm(psi_np.flatten(), 2)))
Error = np.mean(np.abs(psi_np.flatten() - psin1_np.flatten()))
print('Error psi: %e' % (Error))
print('Error phiu: %e' % (np.linalg.norm(phi_np.flatten() - phin_np.flatten(), 2) / np.linalg.norm(phi_np.flatten(), 2)))
Error = np.mean(np.abs(phi_np.flatten() - phin_np.flatten()))
print('Error phi: %e' % (Error))

# 真实值与预测值对比图
nx = psi_np.shape[1]
nt = psi_np.shape[0]

# 重新整形预测结果到时空网格
psin1_grid = psin1_np.reshape(nt, nx)
phin_grid = phin_np.reshape(nt, nx)

# 选择索引41、101和141的时间点进行对比图绘制
time_indices = [41, 101, 141]

for t_idx in time_indices:
    x_values = X_np[t_idx, :] if len(X_np.shape) > 1 else np.linspace(-1, 1, nx)
    psi_values = psi_np[t_idx, :]
    phi_values = phi_np[t_idx, :]
    psin1_values = psin1_grid[t_idx, :]
    phin_values = phin_grid[t_idx, :]

    # ψ 对比图
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_values, psin1_values, 'b-', linewidth=2, label='Prediction')
    ax.plot(x_values, psi_values, 'r--', linewidth=2, label='Numerical')
    ax.axhline(1, color='gray', linestyle='--')
    
    ax.set_xlabel(r'$\hat{x}$', fontsize=16)
    ax.set_ylabel(r'$\hat{\psi}_1$', fontsize=16)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, .2, .4, .6, .8, 1.0])
    
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')
    ax.tick_params(axis='both', labelsize=14)
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.1), fontsize=14, framealpha=0.8, edgecolor='none')
    
    plt.tight_layout()
    plt.savefig(f'{SAVE_DIR}/psin1_t{t_idx}.png', dpi=300, bbox_inches='tight')
    plt.close()

    # φ 对比图
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_values, phin_values, 'b-', linewidth=2, label='Prediction')
    ax.plot(x_values, phi_values, 'r--', linewidth=2, label='Numerical')
    ax.axhline(0, color='gray', linestyle='--')
    
    ax.set_xlabel(r'$\hat{x}$', fontsize=16)
    ax.set_ylabel(r'$\hat{\phi}_1$', fontsize=16)
    
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')
    ax.tick_params(axis='both', labelsize=14)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_ylim(-0.04, 0.04)
    ax.set_yticks([-0.04, -0.02, 0, 0.02, 0.04])
    
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.1), fontsize=14, framealpha=0.8, edgecolor='none')
    
    plt.tight_layout()
    plt.savefig(f'{SAVE_DIR}/phin1_t{t_idx}.png', dpi=300, bbox_inches='tight')
    plt.close()

# 添加x=0时psi随时间变化的图
x_values = x.flatten()
x0_idx = np.abs(x_values).argmin()  # 找到最接近x=0的索引

# 提取真实数据在x=0处随时间的变化
psi_x0_true = psi_np[:, x0_idx]

# 使用归一化的时间值作为x轴数据
normalized_time = t.flatten()

# 生成预测值
t_for_pred = torch.tensor(normalized_time, dtype=torch.float32).reshape(-1, 1).to(device)
x0_tensor = torch.zeros_like(t_for_pred).to(device)
x0_input = torch.cat([t_for_pred, x0_tensor], dim=1)

with torch.no_grad():
    psi_x0_pred, _ = u(x0_input)

psi_x0_pred = psi_x0_pred.cpu().numpy().flatten()

# 画图
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(normalized_time, psi_x0_pred, 'b-', lw=2, label='Prediction')
ax.plot(normalized_time, psi_x0_true, 'r--', lw=2, label='Numerical')

ax.set_xlim(0, 1000)
ax.set_xticks([0, 200, 400, 600, 800, 1000])
ax.set_ylim(0, 0.6)
ax.set_yticks(np.linspace(0, 0.6, 7))

for spine in ax.spines.values():
    spine.set_visible(True)
ax.tick_params(axis='both', labelsize=16)
ax.set_xlabel(r'$\hat{t}$', fontsize=18)
ax.set_ylabel(r'$\hat{\psi}_s$', fontsize=18)
ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.1), fontsize=14, framealpha=0.8, edgecolor='none')
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/psi_x0_time.png', dpi=300, bbox_inches='tight')
plt.close()

# 添加t=0时psi随x的变化图
# 提取t=0时刻（第一个时间点）的数据
t0_idx = 0  # 第一个时间点
x_values = x.flatten()
psi_t0_true = psi_np[t0_idx, :]

# 生成预测值
x_for_pred = torch.tensor(x_values, dtype=torch.float32).reshape(-1, 1).to(device)
t0_tensor = torch.zeros_like(x_for_pred).to(device)  # t=0
t0_input = torch.cat([t0_tensor, x_for_pred], dim=1)

with torch.no_grad():
    psi_t0_pred, _ = u(t0_input)

psi_t0_pred = psi_t0_pred.cpu().numpy().flatten()

# 画图
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x_values, psi_t0_pred, 'b-', lw=2, label='Prediction')
ax.plot(x_values, psi_t0_true, 'r--', lw=2, label='Numerical')

ax.set_xlim(-1.0, 1.0)
ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
ax.set_ylim(0, 1.05)
ax.set_yticks([0, .2, .4, .6, .8, 1.0])

for spine in ax.spines.values():
    spine.set_visible(True)
ax.tick_params(axis='both', labelsize=16)
ax.set_xlabel(r'$\hat{x}$', fontsize=18)
ax.set_ylabel(r'$\hat{\psi}_1$', fontsize=18)
ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.1), fontsize=14, framealpha=0.8, edgecolor='none')
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/psi_t0_x.png', dpi=300, bbox_inches='tight')
plt.close()

# 保存模型
torch.save(u.state_dict(), f'{SAVE_DIR}/pinn_model_adam.pth')

# =====================================================
# 新增：保存所有画图相关的数据到文件，供MATLAB使用
# =====================================================

print("\n开始保存画图数据到文件...")

# 1. 保存采样点分布数据
sampling_data = {
    'X_sampled': X_sampled.cpu().detach().numpy().flatten(),
    'T_sampled': T_sampled.cpu().detach().numpy().flatten(),
    'T_indices_mapped': TIME_START_INDEX + (TIME_END_INDEX - TIME_START_INDEX) * 
                       (T_sampled.cpu().detach().numpy().flatten() - T_sampled.cpu().detach().numpy().min()) / 
                       (T_sampled.cpu().detach().numpy().max() - T_sampled.cpu().detach().numpy().min()),
    'sampling_rate': DATA_SAMPLING_RATE,
    'time_start_index': TIME_START_INDEX,
    'time_end_index': TIME_END_INDEX
}

# 保存为.mat文件
scipy.io.savemat(f'{SAVE_DIR}/sampling_distribution_data.mat', sampling_data)

# 2. 保存损失曲线数据
loss_data = {
    'losses_total': np.array(losses_total),
    'losses_interior_1': np.array(losses_interior_1),
    'losses_interior_2': np.array(losses_interior_2),
    'losses_data_psi': np.array(losses_data_psi),
    'losses_data_phi': np.array(losses_data_phi),
    'total_epochs': epochs,
    'epoch_numbers': np.arange(epochs),
    'optimizer_type': 'Adam'
}

scipy.io.savemat(f'{SAVE_DIR}/loss_curves_data.mat', loss_data)

# 3. 保存特定时间点的对比数据
comparison_data = {}
time_indices = [41, 101, 141]

for t_idx in time_indices:
    x_values = X_np[t_idx, :] if len(X_np.shape) > 1 else np.linspace(-1, 1, nx)
    psi_values = psi_np[t_idx, :]
    phi_values = phi_np[t_idx, :]
    psin1_values = psin1_grid[t_idx, :]
    phin_values = phin_grid[t_idx, :]
    
    comparison_data[f't{t_idx}'] = {
        'x_values': x_values,
        'psi_true': psi_values,
        'psi_pred': psin1_values,
        'phi_true': phi_values,
        'phi_pred': phin_values
    }

scipy.io.savemat(f'{SAVE_DIR}/comparison_data.mat', comparison_data)

# 4. 保存x=0处psi随时间变化的数据
x0_time_data = {
    'normalized_time': normalized_time,
    'psi_x0_true': psi_x0_true,
    'psi_x0_pred': psi_x0_pred,
    'x0_idx': x0_idx
}

scipy.io.savemat(f'{SAVE_DIR}/psi_x0_time_data.mat', x0_time_data)

# 5. 保存t=0时psi随x变化的数据
t0_x_data = {
    'x_values': x_values,
    'psi_t0_true': psi_t0_true,
    'psi_t0_pred': psi_t0_pred,
    't0_idx': t0_idx
}

scipy.io.savemat(f'{SAVE_DIR}/psi_t0_x_data.mat', t0_x_data)

# 6. 保存完整的预测结果和真实数据
full_results_data = {
    'psi_true': psi_np,
    'psi_pred': psin1_grid,
    'phi_true': phi_np,
    'phi_pred': phin_grid,
    'X_grid': X_np,
    'T_grid': T_np,
    'x_coords': x.flatten(),
    't_coords': t.flatten(),
    'nx': nx,
    'nt': nt
}

scipy.io.savemat(f'{SAVE_DIR}/full_results_data.mat', full_results_data)

# 7. 保存误差信息
error_data = {
    'psi_l2_error': np.linalg.norm(psi_np.flatten() - psin1_np.flatten(), 2) / np.linalg.norm(psi_np.flatten(), 2),
    'psi_mean_error': np.mean(np.abs(psi_np.flatten() - psin1_np.flatten())),
    'phi_l2_error': np.linalg.norm(phi_np.flatten() - phin_np.flatten(), 2) / np.linalg.norm(phi_np.flatten(), 2),
    'phi_mean_error': np.mean(np.abs(phi_np.flatten() - phin_np.flatten())),
    'psi_error_field': np.abs(psi_np - psin1_grid),
    'phi_error_field': np.abs(phi_np - phin_grid)
}

scipy.io.savemat(f'{SAVE_DIR}/error_data.mat', error_data)

# 7.5. 保存特定时间点对比数据（扁平化格式，与第二个代码保持一致）
time_indices = [41, 101, 141]
comparison_data_flat = {}

for t_idx in time_indices:
    x_values = X_np[t_idx, :] if len(X_np.shape) > 1 else np.linspace(-1, 1, nx)
    
    # 使用扁平化的键名格式，与第二个代码保持一致
    comparison_data_flat[f't{t_idx}_x'] = x_values
    comparison_data_flat[f't{t_idx}_psi_true'] = psi_np[t_idx, :]
    comparison_data_flat[f't{t_idx}_psi_pred'] = psin1_grid[t_idx, :]
    comparison_data_flat[f't{t_idx}_phi_true'] = phi_np[t_idx, :]
    comparison_data_flat[f't{t_idx}_phi_pred'] = phin_grid[t_idx, :]

# 保存为plot_data_time_comparison1.mat文件
scipy.io.savemat(f'{SAVE_DIR}/plot_data_time_comparison1.mat', comparison_data_flat)

# 8. 保存训练参数和配置信息（Adam版本）
config_data = {
    'mu0': mu0,
    'mi': mi,
    'no': no,
    'rho': rho,
    'eta': eta,
    'a': a,
    'k': k,
    'psic': psic,
    'B0': B0,
    'tau_r': tau_r,
    'va': va,
    'tau_a': tau_a,
    'm': m,
    'epochs': epochs,
    'N': N,
    'data_sampling_rate': DATA_SAMPLING_RATE,
    'time_start_index': TIME_START_INDEX,
    'time_end_index': TIME_END_INDEX,
    'optimizer_type': 'Adam',
    'adam_lr': 3e-4,
    'scheduler_step_size': 5000,
    'scheduler_gamma': 0.9
}

scipy.io.savemat(f'{SAVE_DIR}/config_data.mat', config_data)

# 9. 保存原代码中的cross-section数据
print("保存cross-section数据...")

# 生成网格用于cross-section分析
t_flat = torch.linspace(0, 1000, h).to(device)
x_flat = torch.linspace(-1, 1, h).to(device)

# x=0处的时间序列数据
x_cross_sections = [0]
cross_section_time_data = {}

for i, x_cs in enumerate(x_cross_sections):
    tx = torch.stack([t_flat.to(device), x_cs * torch.ones_like(t_flat).to(device)], dim=1)
    with torch.no_grad():
        psin1, phin = u(tx)
    
    t_flat_np = t_flat.cpu().detach().numpy()
    psin1_np = psin1.cpu().detach().numpy()
    
    cross_section_time_data[f'x_{x_cs}'] = {
        't_values': t_flat_np,
        'psi_values': psin1_np.flatten()
    }

# 不同时刻的空间分布数据
t_cross_sections = [0, 500, 750]
cross_section_space_data = {}

for i, t_cs in enumerate(t_cross_sections):
    tx = torch.stack([t_cs * torch.ones_like(x_flat).to(device), x_flat.to(device)], dim=1)
    with torch.no_grad():
        psin1, phin = u(tx)
    
    x_flat_np = x_flat.cpu().detach().numpy()
    psin1_np = psin1.cpu().detach().numpy()
    phin_np = phin.cpu().detach().numpy()
    
    cross_section_space_data[f't_{t_cs}'] = {
        'x_values': x_flat_np,
        'psi_values': psin1_np.flatten(),
        'phi_values': phin_np.flatten()
    }

# 保存cross-section数据
scipy.io.savemat(f'{SAVE_DIR}/cross_section_time_data.mat', cross_section_time_data)
scipy.io.savemat(f'{SAVE_DIR}/cross_section_space_data.mat', cross_section_space_data)

# 10. 创建训练摘要（Adam版本）
training_summary = {
    'total_epochs': epochs,
    'optimizer_type': 'Adam',
    'final_loss': losses_total[-1],
    'adam_lr': 3e-4,
    'scheduler_step_size': 5000,
    'scheduler_gamma': 0.9,
    'psi_l2_error': np.linalg.norm(psi_np.flatten() - psin1_np.flatten(), 2) / np.linalg.norm(psi_np.flatten(), 2),
    'phi_l2_error': np.linalg.norm(phi_np.flatten() - phin_np.flatten(), 2) / np.linalg.norm(phi_np.flatten(), 2),
    'training_time_seconds': time.time() - start_time
}

# 保存训练摘要
import json
with open(f'{SAVE_DIR}/training_summary.json', 'w') as f:
    json.dump(training_summary, f, indent=2)

# 11. 生成原代码中的综合图表数据（用于复现原始的GridSpec图）
fig_data = {
    'h': h,  # 网格密度
    'x_cross_sections': x_cross_sections,
    't_cross_sections': t_cross_sections
}

scipy.io.savemat(f'{SAVE_DIR}/figure_data.mat', fig_data)

print("所有画图数据已保存完成！")
print("\n保存的文件列表：")
print("1. sampling_distribution_data.mat - 采样点分布数据")
print("2. loss_curves_data.mat - 损失曲线数据 (Adam优化器)")
print("3. comparison_data.mat - 特定时间点对比数据")
print("4. psi_x0_time_data.mat - x=0处psi随时间变化数据")
print("5. psi_t0_x_data.mat - t=0时psi随x变化数据")
print("6. full_results_data.mat - 完整预测结果数据")
print("7. error_data.mat - 误差分析数据")
print("8. config_data.mat - 训练配置参数 (Adam参数)")
print("9. cross_section_time_data.mat - 时间截面数据")
print("10. cross_section_space_data.mat - 空间截面数据")
print("11. figure_data.mat - 图表配置数据")
print("12. training_summary.json - 训练摘要 (Adam版本)")

# 原始cross-section图表（保持与原代码一致）
fig = plt.figure(figsize=(10, 8))
gs = GridSpec(3, 3)

# x=0处的时间序列
for i, x_cs in enumerate(x_cross_sections):
    plt.subplot(gs[0, i])
    tx = torch.stack([t_flat.to(device), x_cs * torch.ones_like(t_flat).to(device)], dim=1)
    with torch.no_grad():
        psin1, phin = u(tx)
    t_flat_cpu = t_flat.cpu()
    psin1_cpu = psin1.cpu()
    plt.plot(t_flat_cpu.detach().numpy(), psin1_cpu.detach().numpy())
    plt.title('x={}'.format(x_cs))
    plt.xlabel('t')
    plt.ylabel('psin1')

# psi的空间分布
for i, t_cs in enumerate(t_cross_sections):
    plt.subplot(gs[1, i])
    tx = torch.stack([t_cs * torch.ones_like(x_flat).to(device), x_flat.to(device)], dim=1)
    with torch.no_grad():
        psin1, phin = u(tx)
    x_flat_cpu = x_flat.cpu()
    psin1_cpu = psin1.cpu()
    plt.plot(x_flat_cpu.detach().numpy(), psin1_cpu.detach().numpy())
    plt.title('t={}'.format(t_cs))
    plt.xlabel('x')
    plt.ylabel('psin1')

# phi的空间分布
for i, t_cs in enumerate(t_cross_sections):
    plt.subplot(gs[2, i])
    tx = torch.stack([t_cs * torch.ones_like(x_flat).to(device), x_flat.to(device)], dim=1)
    with torch.no_grad():
        psin1, phin = u(tx)
    x_flat_cpu = x_flat.cpu()
    phin_cpu = phin.cpu()
    plt.plot(x_flat_cpu.detach().numpy(), phin_cpu.detach().numpy())
    plt.title('t={}'.format(t_cs))
    plt.xlabel('x')
    plt.ylabel('phin')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/cross_sections.png', dpi=300, bbox_inches='tight')
plt.close()

end_time = time.time()
total_training_time = end_time - start_time

print("\n" + "="*50)
print("训练完成！")
print("="*50)
print(f"总训练时间: {total_training_time:.2f} 秒 ({total_training_time/60:.2f} 分钟)")
print(f"处理的时间范围: 索引 {TIME_START_INDEX} 到 {TIME_END_INDEX}")
print(f"数据采样率: {DATA_SAMPLING_RATE*100:.1f}%")
print(f"训练总轮数: {epochs}")
print(f"最终损失: {losses_total[-1]:.6f}")
print(f"所有结果已保存至文件夹: {SAVE_DIR}")
print("\nAdam优化器配置:")
print("- 学习率: 3e-4")
print("- 调度器步长: 3000")
print("- 调度器衰减因子: 0.9")
print("1")
print("="*50)
