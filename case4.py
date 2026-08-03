import numpy as np
import scipy
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
import torch.optim.lr_scheduler as lr_scheduler
from scipy.interpolate import griddata
import os
import sys
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, '/xs/test/soap')
import soap
from soap import SOAP

SAVE_DIR = 'yuxian'
os.makedirs(SAVE_DIR, exist_ok=True)

TIME_START_INDEX = 4
TIME_END_INDEX = 199

DATA_SAMPLING_RATE = 0.02

epochs = 100000
h = 10000
N = 10000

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

np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

def load_data():
    try:
        mat_data = scipy.io.loadmat('psi-1000.mat')
        psi = mat_data['data']
        psi = psi/psic
        t = mat_data['t'].flatten()[:, None]
        x = mat_data['x'].flatten()[:, None]
        t = t/tau_a
        x = x/a

        mat_data1 = scipy.io.loadmat('phi-1000.mat')
        phi = mat_data1['data']
        phi = -phi*k*B0*tau_a/psic
        
        print(f"原始数据形状: psi: {psi.shape}, phi: {phi.shape}")
        print(f"时间点数量: {psi.shape[0]}, 空间点数量: {psi.shape[1]}")
        
        psi_limited = psi[TIME_START_INDEX:TIME_END_INDEX+1, :]
        phi_limited = phi[TIME_START_INDEX:TIME_END_INDEX+1, :]
        t_limited = t[TIME_START_INDEX:TIME_END_INDEX+1]
        
        print(f"限制后数据形状: psi: {psi_limited.shape}, phi: {phi_limited.shape}")
        print(f"限制后时间点数量: {psi_limited.shape[0]}, 空间点数量: {psi_limited.shape[1]}")
        
        X, T = np.meshgrid(x.flatten(), t_limited.flatten())
        
        psi_tensor = torch.from_numpy(psi_limited).to(device, dtype=torch.float32)
        phi_tensor = torch.from_numpy(phi_limited).to(device, dtype=torch.float32)
        X_tensor = torch.from_numpy(X).to(device, dtype=torch.float32)
        T_tensor = torch.from_numpy(T).to(device, dtype=torch.float32)
        
        X_flat = X.flatten()
        T_flat = T.flatten()
        psi_flat = psi_limited.flatten()
        phi_flat = phi_limited.flatten()
        
        total_points = X_flat.shape[0]
        
        if DATA_SAMPLING_RATE < 1.0:
            print(f"执行数据采样，采样率: {DATA_SAMPLING_RATE*100:.1f}%")
            
            sample_size = int(total_points * DATA_SAMPLING_RATE)
            
            indices = np.random.choice(total_points, sample_size, replace=False)
            
            X_sampled = X_flat[indices]
            T_sampled = T_flat[indices]
            psi_sampled = psi_flat[indices]
            phi_sampled = phi_flat[indices]
        else:
            print(f"使用全部数据 (100% 采样)")
            indices = np.arange(total_points)
            X_sampled = X_flat
            T_sampled = T_flat
            psi_sampled = psi_flat
            phi_sampled = phi_flat
        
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
        
        X_tensor_sampled = torch.from_numpy(X_sampled).to(device, dtype=torch.float32).reshape(-1, 1)
        T_tensor_sampled = torch.from_numpy(T_sampled).to(device, dtype=torch.float32).reshape(-1, 1)
        psi_tensor_sampled = torch.from_numpy(psi_sampled).to(device, dtype=torch.float32).reshape(-1, 1)
        phi_tensor_sampled = torch.from_numpy(phi_sampled).to(device, dtype=torch.float32).reshape(-1, 1)
        
        return psi_tensor, phi_tensor, X_tensor, T_tensor, x, t_limited, X_tensor_sampled, T_tensor_sampled, psi_tensor_sampled, phi_tensor_sampled
            
    except Exception as e:
        print(f"加载数据时出错: {e}")
        return None, None, None, None, None, None, None, None, None, None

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

def interior_1(N=N, m=m):
    x = 2 * torch.rand(N, 1) - 1
    t = torch.rand(N, 1) * m
    cond = torch.zeros_like(x)
    x = x.to(device)
    t = t.to(device)
    cond = cond.to(device)
    return x.requires_grad_(True), t.requires_grad_(True), cond

def interior_2(N=N, m=m):
    x = 2 * torch.rand(N, 1) - 1
    t = torch.rand(N, 1) * m
    cond = torch.zeros_like(x)
    x = x.to(device)
    t = t.to(device)
    cond = cond.to(device)
    return x.requires_grad_(True), t.requires_grad_(True), cond

def data_psi():
    return X_sampled.requires_grad_(True), T_sampled.requires_grad_(True), psi_sampled

def data_phi():
    return X_sampled.requires_grad_(True), T_sampled.requires_grad_(True), phi_sampled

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

opt = SOAP(u.parameters(), lr=3e-4, betas=(0.95, 0.95), weight_decay=0.01, precondition_frequency=10)
scheduler = lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6e-7)

def gradients(u, x, order=1):
    if order == 1:
        return torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                                   create_graph=True,
                                   only_inputs=True, )[0]
    else:
        return gradients(gradients(u, x), x, order=order - 1)

def l_interior_1(u):
    x, t, cond = interior_1()
    psin1, phin = u(torch.cat([t, x], dim=1))
    return complex_mse_loss(
        gradients(psin1, t, 1) - x * phin - (tau_a / tau_r) * (gradients(psin1, x, 2) - k ** 2 * a ** 2 * psin1), cond)

def l_interior_2(u):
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

losses_total = []
losses_interior_1 = []
losses_interior_2 = []
losses_data_psi = []
losses_data_phi = []
lr_history = []

start_time = time.time()
for i in range(epochs):
    scheduler.step()
    current_lr = scheduler.get_last_lr()[0]
    lr_history.append(current_lr)
    
    opt.zero_grad()
    
    l1 = l_interior_1(u)
    l2 = l_interior_2(u)
    l3 = l_data_psi(u)
    l4 = l_data_phi(u)
    
    l = l1 + l2 + l3 + l4
    l.backward()
    opt.step()
    
    losses_total.append(l.item())
    losses_interior_1.append(l1.item())
    losses_interior_2.append(l2.item())
    losses_data_psi.append(l3.item())
    losses_data_phi.append(l4.item())
    
    if i % 1000 == 0:
        print(f"Epoch {i}: Total Loss: {l.item():.6f}, LR: {current_lr:.2e}")
        print(f"l1 (Interior 1)= {l1.item():.6f}")
        print(f"l2 (Interior 2)= {l2.item():.6f}")
        print(f"l3 (Data psi)= {l3.item():.6f}")
        print(f"l4 (Data phi)= {l4.item():.6f}")

# 保存损失和学习率数据
np.savetxt(f'{SAVE_DIR}/losses_total.txt', losses_total)
np.savetxt(f'{SAVE_DIR}/losses_interior_1.txt', losses_interior_1)
np.savetxt(f'{SAVE_DIR}/losses_interior_2.txt', losses_interior_2)
np.savetxt(f'{SAVE_DIR}/losses_data_psi.txt', losses_data_psi)
np.savetxt(f'{SAVE_DIR}/losses_data_phi.txt', losses_data_phi)
np.savetxt(f'{SAVE_DIR}/lr_history.txt', lr_history)

# 绘制损失和学习率图
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

ax1.set_yscale('log')
ax1.plot(range(epochs), losses_interior_1, label='Interior 1 Loss', alpha=0.8)
ax1.plot(range(epochs), losses_interior_2, label='Interior 2 Loss', alpha=0.8)
ax1.plot(range(epochs), losses_data_psi, label='Data psi Loss', alpha=0.8)
ax1.plot(range(epochs), losses_data_phi, label='Data phi Loss', alpha=0.8)
ax1.plot(range(epochs), losses_total, label='Total Loss', linewidth=2, color='black')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss (log scale)')
ax1.set_title('Training Loss with SOAP Optimizer and Cosine Annealing')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(range(epochs), lr_history, 'k-', linewidth=2)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Learning Rate')
ax2.set_title('Cosine Annealing Learning Rate Schedule (3e-4 → 1e-6)')
ax2.set_yscale('log')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/loss_and_lr.png', dpi=300, bbox_inches='tight')
plt.close()
print("损失和学习率图已保存")

# 获取预测结果
X_star1 = torch.hstack((T.flatten()[:, None], X.flatten()[:, None]))
with torch.no_grad():
    psin1, phin = u(X_star1)

psi_np = psi.cpu().detach().numpy()
phi_np = phi.cpu().detach().numpy()
psin1_np = psin1.cpu().detach().numpy()
phin_np = phin.cpu().detach().numpy()
X_np = X.cpu().detach().numpy()
T_np = T.cpu().detach().numpy()

# 计算误差
print('Error psiu: %e' % (np.linalg.norm(psi_np.flatten() - psin1_np.flatten(), 2) / np.linalg.norm(psi_np.flatten(), 2)))
Error = np.mean(np.abs(psi_np.flatten() - psin1_np.flatten()))
print('Error psi: %e' % (Error))
print('Error phiu: %e' % (np.linalg.norm(phi_np.flatten() - phin_np.flatten(), 2) / np.linalg.norm(phi_np.flatten(), 2)))
Error = np.mean(np.abs(phi_np.flatten() - phin_np.flatten()))
print('Error phi: %e' % (Error))

# 保存MATLAB数据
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
    'lr_history': np.array(lr_history)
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

# 保存t=0时psi随x变化的数据
t0_idx = 0
psi_t0_true = psi_np[t0_idx, :]

x_for_pred = torch.tensor(x_values, dtype=torch.float32).reshape(-1, 1).to(device)
t0_tensor = torch.zeros_like(x_for_pred).to(device)
t0_input = torch.cat([t0_tensor, x_for_pred], dim=1)

with torch.no_grad():
    psi_t0_pred, _ = u(t0_input)

psi_t0_pred = psi_t0_pred.cpu().numpy().flatten()

scipy.io.savemat(f'{SAVE_DIR}/plot_data_psi_t0_x.mat', {
    'x': x_values,
    'psi_t0_true': psi_t0_true,
    'psi_t0_pred': psi_t0_pred
})

# 保存采样数据信息 - 添加 .detach()
T_sampled_np = T_sampled.detach().cpu().numpy().flatten()
X_sampled_np = X_sampled.detach().cpu().numpy().flatten()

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

print("MATLAB数据文件已保存")

# ========== 绘制PSI对比图 ==========
for t_idx in time_indices:
    x_values = X_np[t_idx, :] if len(X_np.shape) > 1 else np.linspace(-1, 1, nx)
    psi_values = psi_np[t_idx, :]
    psin1_values = psin1_grid[t_idx, :]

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
    print(f"PSI对比图 t={t_idx} 已保存")

# ========== 绘制PHI对比图 ==========
for t_idx in time_indices:
    x_values = X_np[t_idx, :] if len(X_np.shape) > 1 else np.linspace(-1, 1, nx)
    phi_values = phi_np[t_idx, :]
    phin_values = phin_grid[t_idx, :]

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
    print(f"PHI对比图 t={t_idx} 已保存")

# ========== PSI随时间变化图 (x=0) ==========
fig, ax = plt.subplots(figsize=(10, 6))
time_axis = np.arange(psi_np.shape[0])
ax.plot(time_axis, psi_x0_pred, 'b-', lw=2, label='Predicted solution')
ax.plot(time_axis, psi_x0_true, 'r--', lw=2, label='Numerical solution')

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
plt.savefig(f'{SAVE_DIR}/psi_x0_time.png', dpi=300, bbox_inches='tight')
plt.close()
print("PSI随时间变化图 (x=0) 已保存")

# ========== PSI随x变化图 (t=0) ==========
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
plt.savefig(f'{SAVE_DIR}/psi_t0_x.png', dpi=300, bbox_inches='tight')
plt.close()
print("PSI随x变化图 (t=0) 已保存")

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
plt.savefig(f'{SAVE_DIR}/psi_error_heatmap.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("已保存: psi_error_heatmap.png")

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
plt.savefig(f'{SAVE_DIR}/phi_error_heatmap.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("已保存: phi_error_heatmap.png")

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
plt.savefig(f'{SAVE_DIR}/combined_error_heatmap.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("已保存: combined_error_heatmap.png")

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
plt.savefig(f'{SAVE_DIR}/error_vs_time.png', dpi=300, bbox_inches='tight')
plt.close()
print("已保存: error_vs_time.png")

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

# 生成MATLAB绘图脚本
matlab_script = """clear; clc; close all;

load('plot_data_basic.mat');
load('plot_data_time_comparison.mat');
load('plot_data_psi_x0_time.mat');
load('plot_data_psi_t0_x.mat');
load('plot_data_sampling.mat');
load('error_data.mat');

figure('Position', [100, 100, 1200, 800]);

subplot(2,1,1);
semilogy(epochs_array, losses_interior_1, 'DisplayName', 'Interior 1 Loss', 'LineWidth', 1.5);
hold on;
semilogy(epochs_array, losses_interior_2, 'DisplayName', 'Interior 2 Loss', 'LineWidth', 1.5);
semilogy(epochs_array, losses_data_psi, 'DisplayName', 'Data psi Loss', 'LineWidth', 1.5);
semilogy(epochs_array, losses_data_phi, 'DisplayName', 'Data phi Loss', 'LineWidth', 1.5);
semilogy(epochs_array, losses_total, 'k-', 'DisplayName', 'Total Loss', 'LineWidth', 2);
xlabel('Epoch');
ylabel('Loss (log scale)');
title('Training Loss with SOAP Optimizer and Cosine Annealing');
legend('Location', 'best');
grid on;

subplot(2,1,2);
semilogy(epochs_array, lr_history, 'k-', 'LineWidth', 2);
xlabel('Epoch');
ylabel('Learning Rate');
title('Cosine Annealing Learning Rate Schedule (3e-4 → 1e-6)');
grid on;

saveas(gcf, 'loss_and_lr_matlab.png');

figure('Position', [200, 200, 1000, 600]);
scatter(X_sampled, T_indices_sampled, 1, 'red', 'filled', 'MarkerFaceAlpha', 0.5);
xlabel('x');
ylabel('t');
title(sprintf('Sampling Points (%.1f%%)', sampling_rate*100));
xlim([-1.0, 1.0]);
ylim([0, 200]);
xticks([-1.0, -0.5, 0.0, 0.5, 1.0]);
yticks([0, 50, 100, 150, 200]);
box on;

saveas(gcf, sprintf('sampling_distribution_%.2f_matlab.png', sampling_rate));

time_indices = [41, 101, 141];

for i = 1:length(time_indices)
    t_idx = time_indices(i);
    
    x_data = eval(sprintf('t%d_x', t_idx));
    psi_true = eval(sprintf('t%d_psi_true', t_idx));
    psi_pred = eval(sprintf('t%d_psi_pred', t_idx));
    phi_true = eval(sprintf('t%d_phi_true', t_idx));
    phi_pred = eval(sprintf('t%d_phi_pred', t_idx));
    
    figure('Position', [300+i*50, 300+i*50, 1000, 600]);
    plot(x_data, psi_pred, 'b-', 'LineWidth', 2, 'DisplayName', 'Prediction');
    hold on;
    plot(x_data, psi_true, 'r--', 'LineWidth', 2, 'DisplayName', 'Numerical');
    yline(1, '--', 'Color', [0.5 0.5 0.5]);
    
    xlabel('$\\hat{x}$', 'Interpreter', 'latex', 'FontSize', 16);
    ylabel('$\\hat{\\psi}_1$', 'Interpreter', 'latex', 'FontSize', 16);
    xlim([-1.0, 1.0]);
    xticks([-1.0, -0.5, 0.0, 0.5, 1.0]);
    ylim([0, 1.05]);
    yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]);
    legend('Location', 'southeast');
    box on;
    
    saveas(gcf, sprintf('psin1_t%d_matlab.png', t_idx));
    
    figure('Position', [400+i*50, 400+i*50, 1000, 600]);
    plot(x_data, phi_pred, 'b-', 'LineWidth', 2, 'DisplayName', 'Prediction');
    hold on;
    plot(x_data, phi_true, 'r--', 'LineWidth', 2, 'DisplayName', 'Numerical');
    yline(0, '--', 'Color', [0.5 0.5 0.5]);
    
    xlabel('$\\hat{x}$', 'Interpreter', 'latex', 'FontSize', 16);
    ylabel('$\\hat{\\phi}_1$', 'Interpreter', 'latex', 'FontSize', 16);
    xlim([-1.0, 1.0]);
    xticks([-1.0, -0.5, 0.0, 0.5, 1.0]);
    ylim([-0.04, 0.04]);
    yticks([-0.04, -0.02, 0, 0.02, 0.04]);
    legend('Location', 'southeast');
    box on;
    
    saveas(gcf, sprintf('phin1_t%d_matlab.png', t_idx));
end

figure('Position', [500, 500, 1000, 600]);
plot(time, psi_x0_pred, 'b-', 'LineWidth', 2, 'DisplayName', 'Prediction');
hold on;
plot(time, psi_x0_true, 'r--', 'LineWidth', 2, 'DisplayName', 'Numerical');

xlim([0, 200]);
xticks([0, 50, 100, 150, 200]);
ylim([0, 0.5]);
yticks(linspace(0, 0.5, 6));

xlabel('$\\hat{t}$', 'Interpreter', 'latex', 'FontSize', 18);
ylabel('$\\hat{\\psi}_{s}$', 'Interpreter', 'latex', 'FontSize', 18);
legend('Location', 'southeast');
box on;

saveas(gcf, 'psi_x0_time_matlab.png');

figure('Position', [600, 600, 1000, 600]);
plot(x, psi_t0_pred, 'b-', 'LineWidth', 2, 'DisplayName', 'Prediction');
hold on;
plot(x, psi_t0_true, 'r--', 'LineWidth', 2, 'DisplayName', 'Numerical');

xlim([-1.0, 1.0]);
xticks([-1.0, -0.5, 0.0, 0.5, 1.0]);
ylim([0, 1.05]);
yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]);

xlabel('$\\hat{x}$', 'Interpreter', 'latex', 'FontSize', 18);
ylabel('$\\hat{\\psi}_1$', 'Interpreter', 'latex', 'FontSize', 18);
legend('Location', 'southeast');
box on;

saveas(gcf, 'psi_t0_x_matlab.png');

% 新增：误差热力图 - 使用统一标尺
figure('Position', [700, 700, 1200, 600]);

subplot(1,2,1);
imagesc(x_values, time_steps(display_indices), psi_error_grid(display_indices,:));
set(gca, 'YDir', 'normal');
colormap('viridis');
colorbar;
xlabel('$\\hat{x}$', 'Interpreter', 'latex', 'FontSize', 14);
ylabel('$t$', 'Interpreter', 'latex', 'FontSize', 14);
title('$\\hat{\\psi}_1$', 'Interpreter', 'latex', 'FontSize', 16);
axis tight;

subplot(1,2,2);
imagesc(x_values, time_steps(display_indices), phi_error_grid(display_indices,:));
set(gca, 'YDir', 'normal');
colormap('viridis');
colorbar;
xlabel('$\\hat{x}$', 'Interpreter', 'latex', 'FontSize', 14);
ylabel('$t$', 'Interpreter', 'latex', 'FontSize', 14);
title('$\\hat{\\phi}_1$', 'Interpreter', 'latex', 'FontSize', 16);
axis tight;

saveas(gcf, 'combined_error_heatmap_matlab.png');

figure('Position', [800, 800, 1000, 600]);
subplot(2,1,1);
plot(time_steps, mean_psi_error, 'b-', 'LineWidth', 2);
hold on;
plot(time_steps, max_psi_error, 'r--', 'LineWidth', 2);
xlabel('Time Step');
ylabel('Absolute Error');
title('$\\hat{\\psi}_1$ Error vs Time', 'Interpreter', 'latex');
legend('Mean Error', 'Max Error');
grid on;

subplot(2,1,2);
plot(time_steps, mean_phi_error, 'b-', 'LineWidth', 2);
hold on;
plot(time_steps, max_phi_error, 'r--', 'LineWidth', 2);
xlabel('Time Step');
ylabel('Absolute Error');
title('$\\hat{\\phi}_1$ Error vs Time', 'Interpreter', 'latex');
legend('Mean Error', 'Max Error');
grid on;

saveas(gcf, 'error_vs_time_matlab.png');
"""

with open(f'{SAVE_DIR}/plot_results.m', 'w', encoding='utf-8') as f:
    f.write(matlab_script)

end_time = time.time()
print("\n" + "="*60)
print("训练完成！")
print(f"总训练时间: {end_time - start_time:.2f} 秒")
print(f"处理的时间范围: 索引 {TIME_START_INDEX} 到 {TIME_END_INDEX}")
print(f"数据采样率: {DATA_SAMPLING_RATE*100:.1f}%")
print(f"所有结果已保存至文件夹: {SAVE_DIR}")
print("\nSOAP优化器配置:")
print("- 学习率: 3e-4 (初始) → 1e-6 (最小)")
print("- 学习率调度: 余弦退火")
print("- Beta参数: (0.95, 0.95)")
print("="*60)
print("\n生成的图片文件:")
print("- loss_and_lr.png (损失和学习率变化)")
print("- sampling_distribution_*.png (采样点分布)")
print("- psin1_t*.png (PSI对比图)")
print("- phin1_t*.png (PHI对比图)")
print("- psi_x0_time.png (PSI随时间变化)")
print("- psi_t0_x.png (PSI随空间变化)")
print("\n热力图图片（使用统一标尺 PSI_VMAX=0.002, PHI_VMAX=0.0035）：")
print("- psi_error_heatmap.png (ψ误差热力图 - 精简版)")
print("- phi_error_heatmap.png (φ误差热力图 - 精简版)")
print("- combined_error_heatmap.png (组合误差热力图 - 精简版)")
print("- error_vs_time.png (误差随时间变化)")
print("\n生成的MATLAB文件:")
print("- plot_results.m (MATLAB绘图脚本)")
print("- plot_data_*.mat (MATLAB数据文件)")
print("- error_data.mat (误差热力图数据)")
print("="*60)