import numpy as np
import scipy
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
import torch.optim.lr_scheduler as lr_scheduler
from scipy.interpolate import griddata
import os
from matplotlib.ticker import FuncFormatter

# 创建保存目录
SAVE_DIR = 'al'
os.makedirs(SAVE_DIR, exist_ok=True)

# 设置时间范围限制
TIME_START_INDEX = 4    # 开始时间索引
TIME_END_INDEX = 199    # 结束时间索引

# 数据采样率（2%采样率，与第二个代码一致）
DATA_SAMPLING_RATE = 0.02

epochs = 100000  # 训练代数
adam_epochs = 80000  # Adam训练轮数
lbfgs_epochs = 20000  # L-BFGS训练轮数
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

# 加载和采样数据 - 与第二个代码完全一致的数据处理逻辑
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
print(f"t dtype: {t.dtype}")
print(f"x shape: {x.shape}")
print(f"x dtype: {x.dtype}")
print(f"psi dtype: {psi.dtype}")
print(f"psi shape: {psi.shape}")

# Domain and Sampling - 只保留内点函数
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

# 统一数据获取函数
def data_psi():
    # 使用采样数据
    return X_sampled.requires_grad_(True), T_sampled.requires_grad_(True), psi_sampled

def data_phi():
    # 使用采样数据
    return X_sampled.requires_grad_(True), T_sampled.requires_grad_(True), phi_sampled

# Neural Network - 与原代码一致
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

# 初始化Adam优化器和调度器
opt_adam = torch.optim.Adam(params=u.parameters(), lr=3e-4)
scheduler_adam = lr_scheduler.StepLR(opt_adam, step_size=50000, gamma=0.9)

def gradients(u, x, order=1):
    if order == 1:
        return torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                                   create_graph=True,
                                   only_inputs=True, )[0]
    else:
        return gradients(gradients(u, x), x, order=order - 1)

# 只保留PDE损失函数和数据损失函数，去除边界条件和初始条件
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

# 定义总损失函数（用于L-BFGS）
def compute_total_loss():
    l1 = l_interior_1(u)
    l2 = l_interior_2(u)
    l3 = l_data_psi(u)
    l4 = l_data_phi(u)
    return l1 + l2 + l3 + l4, l1, l2, l3, l4

# Training - 只包含4个损失项
losses_total = []
losses_interior_1 = []
losses_interior_2 = []
losses_data_psi = []
losses_data_phi = []
optimizer_history = []  # 记录使用的优化器类型
learning_rates = []  # 记录学习率

start_time = time.time()

print("开始训练...")
print(f"前 {adam_epochs} 轮使用 Adam 优化器")
print(f"后 {lbfgs_epochs} 轮使用 L-BFGS 优化器")

# 第一阶段：使用Adam优化器
print("\n=== 第一阶段：Adam 优化器 ===")
for i in range(adam_epochs):
    scheduler_adam.step()
    
    # 记录当前学习率
    current_lr = opt_adam.param_groups[0]['lr']
    learning_rates.append(current_lr)
    
    opt_adam.zero_grad()
    
    # 计算4个损失项
    l, l1, l2, l3, l4 = compute_total_loss()
    
    l.backward()
    opt_adam.step()
    
    # 记录损失
    losses_total.append(l.item())
    losses_interior_1.append(l1.item())
    losses_interior_2.append(l2.item())
    losses_data_psi.append(l3.item())
    losses_data_phi.append(l4.item())
    optimizer_history.append('Adam')
    
    if i % 1000 == 0:
        print(f"Adam Epoch {i}: Total Loss: {l.item():.6f}, LR: {current_lr:.2e}")
        print(f"  l1 (Interior 1)= {l1.item():.6f}")
        print(f"  l2 (Interior 2)= {l2.item():.6f}")
        print(f"  l3 (Data psi)= {l3.item():.6f}")
        print(f"  l4 (Data phi)= {l4.item():.6f}")

print(f"\nAdam 训练完成！最终损失: {losses_total[-1]:.6f}")

# 第二阶段：使用L-BFGS优化器
print("\n=== 第二阶段：L-BFGS 优化器 ===")

# 初始化L-BFGS优化器
opt_lbfgs = torch.optim.LBFGS(
    u.parameters(), 
    lr=1.0,  # L-BFGS通常使用较大的学习率
    max_iter=20,  # 每次调用的最大迭代次数
    max_eval=None,  # 最大函数评估次数
    tolerance_grad=1e-7,  # 梯度变化容忍度
    tolerance_change=1e-9,  # 参数变化容忍度
    history_size=100,  # 历史信息存储数量
    line_search_fn="strong_wolfe"  # 线搜索方法
)

lbfgs_iter = 0
def closure():
    global lbfgs_iter
    opt_lbfgs.zero_grad()
    l, l1, l2, l3, l4 = compute_total_loss()
    l.backward()
    
    # 记录损失（只在实际的L-BFGS迭代中记录）
    if lbfgs_iter < lbfgs_epochs:
        losses_total.append(l.item())
        losses_interior_1.append(l1.item())
        losses_interior_2.append(l2.item())
        losses_data_psi.append(l3.item())
        losses_data_phi.append(l4.item())
        optimizer_history.append('L-BFGS')
        
        # 记录L-BFGS的学习率（通常是固定的1.0）
        current_lr = opt_lbfgs.param_groups[0]['lr']
        learning_rates.append(current_lr)
        
        if lbfgs_iter % 100 == 0:
            print(f"L-BFGS Iter {lbfgs_iter}: Total Loss: {l.item():.6f}, LR: {current_lr:.2e}")
            print(f"  l1 (Interior 1)= {l1.item():.6f}")
            print(f"  l2 (Interior 2)= {l2.item():.6f}")
            print(f"  l3 (Data psi)= {l3.item():.6f}")
            print(f"  l4 (Data phi)= {l4.item():.6f}")
        
        lbfgs_iter += 1
    
    return l

# 执行L-BFGS优化
for i in range(lbfgs_epochs // 20):  # 因为max_iter=20，所以需要多次调用
    if lbfgs_iter >= lbfgs_epochs:
        break
    opt_lbfgs.step(closure)

print(f"\nL-BFGS 训练完成！最终损失: {losses_total[-1]:.6f}")

# 将损失值列表保存到文件
np.savetxt(f'{SAVE_DIR}/losses_total.txt', losses_total)
np.savetxt(f'{SAVE_DIR}/losses_interior_1.txt', losses_interior_1)
np.savetxt(f'{SAVE_DIR}/losses_interior_2.txt', losses_interior_2)
np.savetxt(f'{SAVE_DIR}/losses_data_psi.txt', losses_data_psi)
np.savetxt(f'{SAVE_DIR}/losses_data_phi.txt', losses_data_phi)
np.savetxt(f'{SAVE_DIR}/learning_rates.txt', learning_rates)

# 保存优化器历史
with open(f'{SAVE_DIR}/optimizer_history.txt', 'w') as f:
    for opt_type in optimizer_history:
        f.write(f"{opt_type}\n")

# 绘制损失变化图（包含优化器切换标记）
plt.figure(figsize=(12, 8))

# 创建两个子图
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# 第一个子图：对数刻度损失
ax1.set_yscale('log')
ax1.plot(range(len(losses_interior_1)), losses_interior_1, label='Interior 1 Loss', alpha=0.8)
ax1.plot(range(len(losses_interior_2)), losses_interior_2, label='Interior 2 Loss', alpha=0.8)
ax1.plot(range(len(losses_data_psi)), losses_data_psi, label='Data psi Loss', alpha=0.8)
ax1.plot(range(len(losses_data_phi)), losses_data_phi, label='Data phi Loss', alpha=0.8)
ax1.plot(range(len(losses_total)), losses_total, label='Total Loss', linewidth=2, color='black')

# 添加优化器切换线
ax1.axvline(x=adam_epochs, color='red', linestyle='--', linewidth=2, label='Adam → L-BFGS')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss (log scale)')
ax1.set_title('Training Loss with Adam + L-BFGS')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 第二个子图：线性刻度损失（放大L-BFGS部分）
ax2.plot(range(len(losses_interior_1)), losses_interior_1, label='Interior 1 Loss', alpha=0.8)
ax2.plot(range(len(losses_interior_2)), losses_interior_2, label='Interior 2 Loss', alpha=0.8)
ax2.plot(range(len(losses_data_psi)), losses_data_psi, label='Data psi Loss', alpha=0.8)
ax2.plot(range(len(losses_data_phi)), losses_data_phi, label='Data phi Loss', alpha=0.8)
ax2.plot(range(len(losses_total)), losses_total, label='Total Loss', linewidth=2, color='black')

# 添加优化器切换线
ax2.axvline(x=adam_epochs, color='red', linestyle='--', linewidth=2, label='Adam → L-BFGS')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss (linear scale)')
ax2.set_title('Training Loss (Linear Scale) - L-BFGS Phase Detail')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 设置L-BFGS部分的x轴范围以便更好地观察
if len(losses_total) > adam_epochs:
    ax2.set_xlim(adam_epochs - 1000, len(losses_total))

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/loss_adam_lbfgs.png', dpi=300, bbox_inches='tight')
plt.close()

# 绘制学习率变化图
plt.figure(figsize=(12, 6))
plt.plot(range(len(learning_rates)), learning_rates, linewidth=2, color='green')
plt.axvline(x=adam_epochs, color='red', linestyle='--', linewidth=2, label='Adam → L-BFGS')
plt.xlabel('Epoch')
plt.ylabel('Learning Rate')
plt.title('Learning Rate Schedule')
plt.yscale('log')  # 使用对数刻度更好地显示学习率变化
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/learning_rate_schedule.png', dpi=300, bbox_inches='tight')
plt.close()

# 绘制结合损失和学习率的图
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# 上图：损失（对数刻度）
ax1.set_yscale('log')
ax1.plot(range(len(losses_total)), losses_total, label='Total Loss', linewidth=2, color='black')
ax1.axvline(x=adam_epochs, color='red', linestyle='--', linewidth=2, label='Adam → L-BFGS')
ax1.set_ylabel('Loss (log scale)')
ax1.set_title('Training Loss and Learning Rate')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 下图：学习率（对数刻度）
ax2.set_yscale('log')
ax2.plot(range(len(learning_rates)), learning_rates, linewidth=2, color='green', label='Learning Rate')
ax2.axvline(x=adam_epochs, color='red', linestyle='--', linewidth=2, label='Adam → L-BFGS')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Learning Rate (log scale)')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/loss_and_lr_combined.png', dpi=300, bbox_inches='tight')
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

# 真实值与预测值对比图 - 与第二个代码一致的代码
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
    plt.savefig(f'{SAVE_DIR}/psin1_t{t_idx}_adam_lbfgs.png', dpi=300, bbox_inches='tight')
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
    plt.savefig(f'{SAVE_DIR}/phin1_t{t_idx}_adam_lbfgs.png', dpi=300, bbox_inches='tight')
    plt.close()

# ========== 修改的PSI随时间变化图 ==========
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
plt.savefig(f'{SAVE_DIR}/psi_x0_time_adam_lbfgs.png', dpi=300, bbox_inches='tight')
plt.close()

# ========== t=0时psi随x的变化图（修改图例） ==========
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
ax.plot(x_values, psi_t0_pred, 'b-', lw=2, label='Predicted solution')
ax.plot(x_values, psi_t0_true, 'r--', lw=2, label='Numerical solution')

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
plt.savefig(f'{SAVE_DIR}/psi_t0_x_adam_lbfgs.png', dpi=300, bbox_inches='tight')
plt.close()

# ========== 修改后的误差热力图（使用统一标尺 PSI_VMAX=0.002, PHI_VMAX=0.0035） ==========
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
plt.savefig(f'{SAVE_DIR}/psi_error_heatmap_adam_lbfgs.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("已保存: psi_error_heatmap_adam_lbfgs.png")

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
plt.savefig(f'{SAVE_DIR}/phi_error_heatmap_adam_lbfgs.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("已保存: phi_error_heatmap_adam_lbfgs.png")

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
plt.savefig(f'{SAVE_DIR}/combined_error_heatmap_adam_lbfgs.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("已保存: combined_error_heatmap_adam_lbfgs.png")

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
plt.savefig(f'{SAVE_DIR}/error_vs_time_adam_lbfgs.png', dpi=300, bbox_inches='tight')
plt.close()
print("已保存: error_vs_time_adam_lbfgs.png")

# ===== 保存误差数据到MATLAB文件 =====
scipy.io.savemat(f'{SAVE_DIR}/error_data_adam_lbfgs.mat', {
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
print("已保存: error_data_adam_lbfgs.mat")

# 保存模型
torch.save(u.state_dict(), f'{SAVE_DIR}/pinn_model_adam_lbfgs.pth')

# 创建训练摘要
training_summary = {
    'total_epochs': len(losses_total),
    'adam_epochs': adam_epochs,
    'lbfgs_epochs': len(losses_total) - adam_epochs,
    'final_loss': losses_total[-1],
    'adam_final_loss': losses_total[adam_epochs-1] if adam_epochs <= len(losses_total) else None,
    'lbfgs_initial_loss': losses_total[adam_epochs] if adam_epochs < len(losses_total) else None,
    'lbfgs_final_loss': losses_total[-1] if len(losses_total) > adam_epochs else None,
    'improvement_ratio': losses_total[adam_epochs-1] / losses_total[-1] if adam_epochs < len(losses_total) else 1.0,
    'adam_initial_lr': learning_rates[0] if learning_rates else None,
    'adam_final_lr': learning_rates[adam_epochs-1] if adam_epochs <= len(learning_rates) else None,
    'lbfgs_lr': learning_rates[adam_epochs] if adam_epochs < len(learning_rates) else None,
    'lr_decay_ratio': learning_rates[0] / learning_rates[adam_epochs-1] if adam_epochs <= len(learning_rates) and learning_rates[adam_epochs-1] > 0 else None
}

# 保存训练摘要
import json
with open(f'{SAVE_DIR}/training_summary.json', 'w') as f:
    json.dump(training_summary, f, indent=2)

# =====================================================
# 保存所有画图相关的数据到文件，供MATLAB使用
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

scipy.io.savemat(f'{SAVE_DIR}/sampling_distribution_data.mat', sampling_data)

# 2. 保存损失曲线数据
loss_data = {
    'losses_total': np.array(losses_total),
    'losses_interior_1': np.array(losses_interior_1),
    'losses_interior_2': np.array(losses_interior_2),
    'losses_data_psi': np.array(losses_data_psi),
    'losses_data_phi': np.array(losses_data_phi),
    'adam_epochs': adam_epochs,
    'total_epochs': len(losses_total),
    'epoch_numbers': np.arange(len(losses_total)),
    'learning_rates': np.array(learning_rates),
    'optimizer_types': optimizer_history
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

# 8. 保存训练参数和配置信息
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
    'adam_epochs': adam_epochs,
    'lbfgs_epochs': lbfgs_epochs,
    'N': N,
    'data_sampling_rate': DATA_SAMPLING_RATE,
    'time_start_index': TIME_START_INDEX,
    'time_end_index': TIME_END_INDEX
}

scipy.io.savemat(f'{SAVE_DIR}/config_data.mat', config_data)

print("所有画图数据已保存完成！")
print("\n保存的文件列表：")
print("1. sampling_distribution_data.mat - 采样点分布数据")
print("2. loss_curves_data.mat - 损失曲线数据（包含学习率）")
print("3. comparison_data.mat - 特定时间点对比数据")
print("4. psi_x0_time_data.mat - x=0处psi随时间变化数据")
print("5. psi_t0_x_data.mat - t=0时psi随x变化数据")
print("6. full_results_data.mat - 完整预测结果数据")
print("7. error_data.mat - 误差分析数据")
print("8. config_data.mat - 训练配置参数")
print("9. error_data_adam_lbfgs.mat - 误差热力图数据")
print("\n热力图图片（使用统一标尺 PSI_VMAX=0.002, PHI_VMAX=0.0035）：")
print("10. psi_error_heatmap_adam_lbfgs.png - ψ误差热力图（精简版）")
print("11. phi_error_heatmap_adam_lbfgs.png - φ误差热力图（精简版）")
print("12. combined_error_heatmap_adam_lbfgs.png - 组合误差热力图（精简版）")
print("13. error_vs_time_adam_lbfgs.png - 误差随时间变化")

end_time = time.time()
total_training_time = end_time - start_time

print("\n" + "="*50)
print("训练完成！")
print("="*50)
print(f"总训练时间: {total_training_time:.2f} 秒 ({total_training_time/60:.2f} 分钟)")
print(f"处理的时间范围: 索引 {TIME_START_INDEX} 到 {TIME_END_INDEX}")
print(f"数据采样率: {DATA_SAMPLING_RATE*100:.1f}%")
print(f"训练总轮数: {len(losses_total)}")
print(f"Adam 训练轮数: {adam_epochs}")
print(f"L-BFGS 训练轮数: {len(losses_total) - adam_epochs}")
print(f"Adam 初始学习率: {training_summary['adam_initial_lr']:.2e}")
print(f"Adam 最终学习率: {training_summary['adam_final_lr']:.2e}")
print(f"学习率衰减倍数: {training_summary['lr_decay_ratio']:.2f}x" if training_summary['lr_decay_ratio'] else "N/A")
print(f"L-BFGS 学习率: {training_summary['lbfgs_lr']:.2e}")
print(f"Adam 最终损失: {training_summary['adam_final_loss']:.6f}")
print(f"L-BFGS 最终损失: {training_summary['lbfgs_final_loss']:.6f}")
if training_summary['improvement_ratio'] > 1:
    print(f"L-BFGS 改进倍数: {training_summary['improvement_ratio']:.2f}x")
print(f"所有结果已保存至文件夹: {SAVE_DIR}")
print("="*50)