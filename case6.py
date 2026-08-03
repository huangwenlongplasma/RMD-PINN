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

sys.path.insert(0, 'xsnewsoap')
import soap
from soap import SOAP

SAVE_DIR = 'xuexilv2'
os.makedirs(SAVE_DIR, exist_ok=True)

TIME_START_INDEX = 4
TIME_END_INDEX = 199

DATA_SAMPLING_RATE = 0.02

epochs = 100000
h = 10000
N = 10000

mu0 = 4  np.pi  1e-7
mi = 1.67e-27
no = 1e19
rho = no  mi
eta = 1e-5
a = 0.5
k = 1  a
psic = 1e-4
B0 = 0.2
tau_r = mu0  (a  2)  eta
va = B0  np.sqrt(mu0  rho)
tau_a = a  va
m = 1000

device = torch.device(cuda if torch.cuda.is_available() else cpu)
print(f使用设备 {device})
dtype = torch.float32

np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available()
    torch.cuda.manual_seed_all(42)

def load_data()
    try
        mat_data = scipy.io.loadmat('psi-1000.mat')
        psi = mat_data['data']
        psi = psipsic
        t = mat_data['t'].flatten()[, None]
        x = mat_data['x'].flatten()[, None]
        t = ttau_a
        x = xa

        mat_data1 = scipy.io.loadmat('phi-1000.mat')
        phi = mat_data1['data']
        phi = -phikB0tau_apsic
        
        print(f原始数据形状 psi {psi.shape}, phi {phi.shape})
        print(f时间点数量 {psi.shape[0]}, 空间点数量 {psi.shape[1]})
        
        psi_limited = psi[TIME_START_INDEXTIME_END_INDEX+1, ]
        phi_limited = phi[TIME_START_INDEXTIME_END_INDEX+1, ]
        t_limited = t[TIME_START_INDEXTIME_END_INDEX+1]
        
        print(f限制后数据形状 psi {psi_limited.shape}, phi {phi_limited.shape})
        print(f限制后时间点数量 {psi_limited.shape[0]}, 空间点数量 {psi_limited.shape[1]})
        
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
        
        if DATA_SAMPLING_RATE  1.0
            print(f执行数据采样，采样率 {DATA_SAMPLING_RATE100.1f}%)
            
            sample_size = int(total_points  DATA_SAMPLING_RATE)
            
            indices = np.random.choice(total_points, sample_size, replace=False)
            
            X_sampled = X_flat[indices]
            T_sampled = T_flat[indices]
            psi_sampled = psi_flat[indices]
            phi_sampled = phi_flat[indices]
        else
            print(f使用全部数据 (100% 采样))
            indices = np.arange(total_points)
            X_sampled = X_flat
            T_sampled = T_flat
            psi_sampled = psi_flat
            phi_sampled = phi_flat
        
        t_min = np.min(T_sampled)
        t_max = np.max(T_sampled)

        def map_to_index(t)
            return TIME_START_INDEX + (TIME_END_INDEX - TIME_START_INDEX)  (t - t_min)  (t_max - t_min)

        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111)

        T_indices = map_to_index(T_sampled)

        ax.scatter(X_sampled, T_indices, s=1, alpha=0.5, color='red')
        ax.set_xlabel('x',fontsize=14)
        ax.set_ylabel('t',fontsize=14)
        ax.set_title(f'Sampling Points ({DATA_SAMPLING_RATE100.1f}%)')
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(0, 200)

        y_ticks = [0, 50, 100, 150, 200]
        ax.set_yticks(y_ticks)
        x_ticks = [-1.0, -0.5, 0.0, 0.5, 1.0]
        ax.set_xticks(x_ticks)

        for spine in ax.spines.values()
            spine.set_visible(True)

        ax.xaxis.set_ticks_position('bottom')
        ax.yaxis.set_ticks_position('left')
        ax.spines['left'].set_bounds(0, 200)
        ax.spines['right'].set_bounds(0, 200)
        ax.spines['bottom'].set_bounds(-1.0, 1.0)
        ax.spines['top'].set_bounds(-1.0, 1.0)

        plt.subplots_adjust(left=0.15, right=0.95, bottom=0.1, top=0.85)
        ax.tick_params(axis='both', labelsize=12)

        plt.savefig(f'{SAVE_DIR}sampling_distribution_{DATA_SAMPLING_RATE.2f}.png',
            dpi=300, bbox_inches='tight')
        plt.close()
        
        X_tensor_sampled = torch.from_numpy(X_sampled).to(device, dtype=torch.float32).reshape(-1, 1)
        T_tensor_sampled = torch.from_numpy(T_sampled).to(device, dtype=torch.float32).reshape(-1, 1)
        psi_tensor_sampled = torch.from_numpy(psi_sampled).to(device, dtype=torch.float32).reshape(-1, 1)
        phi_tensor_sampled = torch.from_numpy(phi_sampled).to(device, dtype=torch.float32).reshape(-1, 1)
        
        return psi_tensor, phi_tensor, X_tensor, T_tensor, x, t_limited, X_tensor_sampled, T_tensor_sampled, psi_tensor_sampled, phi_tensor_sampled
            
    except Exception as e
        print(f加载数据时出错 {e})
        return None, None, None, None, None, None, None, None, None, None

psi, phi, X, T, x, t, X_sampled, T_sampled, psi_sampled, phi_sampled = load_data()

if psi is None
    print(无法加载数据，程序退出)
    exit(1)

print(数据加载成功)
print(ft dtype {t.dtype})
print(fx shape {x.shape})
print(fx dtype {x.dtype})
print(fpsi dtype {psi.dtype})
print(fpsi shape {psi.shape})

def interior_1(N=N, m=m)
    x = 2  torch.rand(N, 1) - 1
    t = torch.rand(N, 1)  m
    cond = torch.zeros_like(x)
    x = x.to(device)
    t = t.to(device)
    cond = cond.to(device)
    return x.requires_grad_(True), t.requires_grad_(True), cond

def interior_2(N=N, m=m)
    x = 2  torch.rand(N, 1) - 1
    t = torch.rand(N, 1)  m
    cond = torch.zeros_like(x)
    x = x.to(device)
    t = t.to(device)
    cond = cond.to(device)
    return x.requires_grad_(True), t.requires_grad_(True), cond

def data_psi()
    return X_sampled.requires_grad_(True), T_sampled.requires_grad_(True), psi_sampled

def data_phi()
    return X_sampled.requires_grad_(True), T_sampled.requires_grad_(True), phi_sampled

class PINN(torch.nn.Module)
    def __init__(self)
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

    def forward(self, x)
        shared_features = self.shared_net(x)
        psin1 = self.output_net1(shared_features)
        phin = self.output_net2(shared_features)
        return psin1, phin

complex_mse_loss = torch.nn.MSELoss().to(device)
u = PINN().to(device)

opt = SOAP(u.parameters(), lr=3e-4, betas=(0.95, 0.95), weight_decay=0.01, precondition_frequency=10)
scheduler = lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6e-7)

class AdaptiveWeights
    def __init__(self, num_losses, alpha=0.5, initial_weights=None)
        self.num_losses = num_losses
        self.alpha = alpha
        if initial_weights is None
            self.weights = [1.0]  num_losses
        else
            self.weights = initial_weights.copy()
        self.loss_history = []
        
    def update(self, current_losses)
        self.loss_history.append(current_losses)
        
        if len(self.loss_history)  10
            recent_losses = np.array(self.loss_history[-10])
            avg_losses = np.mean(recent_losses, axis=0)
            
            relative_rates = avg_losses  (np.mean(avg_losses) + 1e-10)
            
            new_weights = 1.0  (relative_rates + 1e-10)
            new_weights = new_weights  np.sum(new_weights)  self.num_losses
            
            for i in range(self.num_losses)
                self.weights[i] = self.alpha  self.weights[i] + (1 - self.alpha)  new_weights[i]
        
        return self.weights
    
    def get_weights(self)
        return self.weights

class AdaptiveLRScheduler
    def __init__(self, optimizer, patience=5000, decay_factor=0.5, window_size=2000, min_improvement=0.01)
        self.optimizer = optimizer
        self.patience = patience
        self.decay_factor = decay_factor
        self.window_size = window_size
        self.min_improvement = min_improvement
        
        self.best_loss = float('inf')
        self.wait = 0
        self.no_improvement_count = 0
        self.loss_history = []
        
    def step(self, current_loss)
        self.loss_history.append(current_loss)
        
        significant_improvement = current_loss  self.best_loss  (1 - self.min_improvement)
        
        if significant_improvement
            self.best_loss = current_loss
            self.wait = 0
            
            if (len(self.loss_history) = self.window_size and
                sum(self.loss_history[-self.window_size])  self.window_size = self.best_loss  1.05)
                
                for param_group in self.optimizer.param_groups
                    param_group['lr'] = 1.1
                print(fLearning rate increased to {param_group['lr'].2e})
                
        else
            self.wait += 1
            
            if self.wait % (self.patience  2) == 0
                self.no_improvement_count += 1
            
            if self.wait = self.patience
                actual_decay = self.decay_factor  (1 + 0.1  self.no_improvement_count)
                for param_group in self.optimizer.param_groups
                    param_group['lr'] = actual_decay
                print(fLearning rate decreased to {param_group['lr'].2e} (decay factor {actual_decay.3f}))
                self.wait = 0
        
        return self.optimizer.param_groups[0]['lr']

initial_weights = [1.0, 1.0, 1.0, 1.0]
adaptive_weights = AdaptiveWeights(4, alpha=0.8, initial_weights=initial_weights)
adaptive_lr_scheduler = AdaptiveLRScheduler(opt)

clearer_labels = ['PDE_1', 'PDE_2', 'Data_psi', 'Data_phi']

grad_norm_history = []
grad_norms_interior_1 = []
grad_norms_interior_2 = []
grad_norms_data_psi = []
grad_norms_data_phi = []
weight_history = []

def compute_grad_norm_for_loss(loss, model)
    for param in model.parameters()
        if param.grad is not None
            param.grad.zero_()
    
    loss.backward(retain_graph=True)
    
    total_norm = 0
    for param in model.parameters()
        if param.grad is not None
            param_norm = param.grad.data.norm(2)
            total_norm += param_norm.item()  2
    total_norm = total_norm  0.5
    
    return total_norm

def gradients(u, x, order=1)
    if order == 1
        return torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u),
                                   create_graph=True,
                                   only_inputs=True, )[0]
    else
        return gradients(gradients(u, x), x, order=order - 1)

def l_interior_1(u)
    x, t, cond = interior_1()
    psin1, phin = u(torch.cat([t, x], dim=1))
    return complex_mse_loss(
        gradients(psin1, t, 1) - x  phin - (tau_a  tau_r)  (gradients(psin1, x, 2) - k  2  a  2  psin1), cond)

def l_interior_2(u)
    x, t, cond = interior_2()
    psin1, phin = u(torch.cat([t, x], dim=1))
    return complex_mse_loss(
        gradients(gradients(phin, x, 2), t, 1) - k  2  a  2  gradients(phin, t, 1) + (k  a)  2  x  (
                    gradients(psin1, x, 2) - k  2  a  2  psin1), cond)

def l_data_psi(u)
    X, T, cond = data_psi()
    X_star = torch.cat([T, X], dim=1)
    psin1, phin = u(X_star)
    return complex_mse_loss(psin1, cond)

def l_data_phi(u)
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
for i in range(epochs)
    scheduler.step()
    current_lr = scheduler.get_last_lr()[0]
    
    opt.zero_grad()
    
    l1 = l_interior_1(u)
    l2 = l_interior_2(u)
    l3 = l_data_psi(u)
    l4 = l_data_phi(u)
    
    if i % 100 == 0 or i  10
        grad_norm_l1 = compute_grad_norm_for_loss(l1, u)
        grad_norm_l2 = compute_grad_norm_for_loss(l2, u)
        grad_norm_l3 = compute_grad_norm_for_loss(l3, u)
        grad_norm_l4 = compute_grad_norm_for_loss(l4, u)
        
        grad_norms_interior_1.append((i, grad_norm_l1))
        grad_norms_interior_2.append((i, grad_norm_l2))
        grad_norms_data_psi.append((i, grad_norm_l3))
        grad_norms_data_phi.append((i, grad_norm_l4))
        
        opt.zero_grad()
    
    current_losses = [l1.item(), l2.item(), l3.item(), l4.item()]
    
    if i % 500 == 0
        weights = adaptive_weights.update(current_losses)
    else
        weights = adaptive_weights.weights
    
    weight_history.append(adaptive_weights.get_weights())
    
    l = weights[0]  l1 + weights[1]  l2 + weights[2]  l3 + weights[3]  l4
    
    adaptive_lr = adaptive_lr_scheduler.step(l.item())
    lr_history.append(adaptive_lr)
    
    l.backward()
    
    total_norm = 0
    for p in u.parameters()
        if p.grad is not None
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item()  2
    total_norm = total_norm  0.5
    grad_norm_history.append(total_norm)
    
    opt.step()
    
    losses_total.append(l.item())
    losses_interior_1.append(l1.item())
    losses_interior_2.append(l2.item())
    losses_data_psi.append(l3.item())
    losses_data_phi.append(l4.item())
    
    if i % 1000 == 0
        print(fEpoch {i} Total Loss {l.item().6f}, LR {adaptive_lr.2e})
        print(fWeights {adaptive_weights.get_weights()})
        print(fl1 ({clearer_labels[0]})= {l1.item().6f})
        print(fl2 ({clearer_labels[1]})= {l2.item().6f})
        print(fl3 ({clearer_labels[2]})= {l3.item().6f})
        print(fl4 ({clearer_labels[3]})= {l4.item().6f})
        print(fBest loss so far {adaptive_lr_scheduler.best_loss.6f})
        print(fWait count {adaptive_lr_scheduler.wait}, No improvement count {adaptive_lr_scheduler.no_improvement_count})

np.savetxt(f'{SAVE_DIR}losses_total.txt', losses_total)
np.savetxt(f'{SAVE_DIR}losses_interior_1.txt', losses_interior_1)
np.savetxt(f'{SAVE_DIR}losses_interior_2.txt', losses_interior_2)
np.savetxt(f'{SAVE_DIR}losses_data_psi.txt', losses_data_psi)
np.savetxt(f'{SAVE_DIR}losses_data_phi.txt', losses_data_phi)
np.savetxt(f'{SAVE_DIR}lr_history.txt', lr_history)

np.savetxt(f'{SAVE_DIR}weight_history.txt', np.array(weight_history))
np.savetxt(f'{SAVE_DIR}grad_norm_history.txt', np.array(grad_norm_history))

np.savetxt(f'{SAVE_DIR}grad_norm_l1.txt', np.array(grad_norms_interior_1))
np.savetxt(f'{SAVE_DIR}grad_norm_l2.txt', np.array(grad_norms_interior_2))
np.savetxt(f'{SAVE_DIR}grad_norm_l3.txt', np.array(grad_norms_data_psi))
np.savetxt(f'{SAVE_DIR}grad_norm_l4.txt', np.array(grad_norms_data_phi))

# 绘制权重变化图
plt.figure(figsize=(10, 6))
weight_history_np = np.array(weight_history)
for i in range(len(clearer_labels))
    plt.plot(range(epochs), weight_history_np[, i], label=clearer_labels[i])
plt.xlabel('Epoch')
plt.ylabel('Weight Value')
plt.title(f'Adaptive Weight Changes')
plt.ticklabel_format(axis='x', style='sci', scilimits=(0,0))
plt.legend(
    loc='upper right',
    bbox_to_anchor=(1.0, 1.0),
    fontsize=10,
    framealpha=0.8,
    edgecolor='none',
    ncol=2
)
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}weight_changes.png', dpi=300, bbox_inches='tight')
plt.close()

# 绘制总梯度范数
plt.figure(figsize=(10, 6))
plt.semilogy(range(epochs), grad_norm_history)
plt.xlabel('Epoch')
plt.ylabel('Gradient Norm')
plt.title(f'Total Gradient Norm (Sampling Rate {DATA_SAMPLING_RATE100.1f}%)')
plt.ticklabel_format(axis='x', style='sci', scilimits=(0,0))
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}gradient_norm.png', dpi=300, bbox_inches='tight')
plt.close()

# 绘制各损失梯度范数
plt.figure(figsize=(15, 10))

epochs_l1, norms_l1 = zip(grad_norms_interior_1)
epochs_l2, norms_l2 = zip(grad_norms_interior_2)
epochs_l3, norms_l3 = zip(grad_norms_data_psi)
epochs_l4, norms_l4 = zip(grad_norms_data_phi)

plt.plot(epochs_l1, norms_l1, '-', label=clearer_labels[0])
plt.plot(epochs_l2, norms_l2, '-', label=clearer_labels[1])
plt.plot(epochs_l3, norms_l3, '-', label=clearer_labels[2])
plt.plot(epochs_l4, norms_l4, '-', label=clearer_labels[3])

plt.xlabel('Epoch')
plt.ylabel('Gradient Norm')
plt.title('Gradient Norms of Different Loss Terms')
plt.ticklabel_format(axis='x', style='sci', scilimits=(0,0))
plt.legend(
    loc='upper right',
    bbox_to_anchor=(1.0, 1.0),
    fontsize=10,
    framealpha=0.8,
    edgecolor='none',
    ncol=2
)
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}individual_gradient.png', dpi=300, bbox_inches='tight')
plt.close()

# 绘制各损失梯度范数(对数)
plt.figure(figsize=(10, 6))
plt.yscale('log')

plt.plot(epochs_l1, norms_l1, '-', label=clearer_labels[0])
plt.plot(epochs_l2, norms_l2, '-', label=clearer_labels[1])
plt.plot(epochs_l3, norms_l3, '-', label=clearer_labels[2])
plt.plot(epochs_l4, norms_l4, '-', label=clearer_labels[3])

plt.xlabel('Epoch')
plt.ylabel('Gradient Norm')
plt.title('Gradient Norms of Different Loss Terms (Log Scale)')
plt.ticklabel_format(axis='x', style='sci', scilimits=(0,0))
plt.legend(
    loc='upper right',
    bbox_to_anchor=(1.0, 1.0),
    fontsize=10,
    framealpha=0.8,
    edgecolor='none',
    ncol=2
)
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}individual_log_gradient.png', dpi=300, bbox_inches='tight')
plt.close()

# 绘制损失、学习率和权重
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15))

ax1.set_yscale('log')
ax1.plot(range(epochs), losses_interior_1, label=clearer_labels[0], alpha=0.8)
ax1.plot(range(epochs), losses_interior_2, label=clearer_labels[1], alpha=0.8)
ax1.plot(range(epochs), losses_data_psi, label=clearer_labels[2], alpha=0.8)
ax1.plot(range(epochs), losses_data_phi, label=clearer_labels[3], alpha=0.8)
ax1.plot(range(epochs), losses_total, label='Total Loss', linewidth=2, color='black')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss (log scale)')
ax1.set_title('Training Loss with SOAP Optimizer and Cosine Annealing + Adaptive Weights')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(range(epochs), lr_history, 'k-', linewidth=2)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Learning Rate')
ax2.set_title('Adaptive Learning Rate Schedule (SOAP + Cosine Annealing + Adaptive Adjustment)')
ax2.set_yscale('log')
ax2.grid(True, alpha=0.3)

weight_history_np = np.array(weight_history)
for i in range(len(clearer_labels))
    ax3.plot(range(epochs), weight_history_np[, i], label=clearer_labels[i])
ax3.set_xlabel('Epoch')
ax3.set_ylabel('Weight Value')
ax3.set_title('Adaptive Weight Changes')
ax3.legend()
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}loss_lr_weight.png', dpi=300, bbox_inches='tight')
plt.close()

# 获取预测结果
X_star1 = torch.hstack((T.flatten()[, None], X.flatten()[, None]))
with torch.no_grad()
    psin1, phin = u(X_star1)

psi_np = psi.cpu().detach().numpy()
phi_np = phi.cpu().detach().numpy()
psin1_np = psin1.cpu().detach().numpy()
phin_np = phin.cpu().detach().numpy()
X_np = X.cpu().detach().numpy()
T_np = T.cpu().detach().numpy()

print('Error psiu %e' % (np.linalg.norm(psi_np.flatten() - psin1_np.flatten(), 2)  np.linalg.norm(psi_np.flatten(), 2)))
Error = np.mean(np.abs(psi_np.flatten() - psin1_np.flatten()))
print('Error psi %e' % (Error))
print('Error phiu %e' % (np.linalg.norm(phi_np.flatten() - phin_np.flatten(), 2)  np.linalg.norm(phi_np.flatten(), 2)))
Error = np.mean(np.abs(phi_np.flatten() - phin_np.flatten()))
print('Error phi %e' % (Error))

# 保存MATLAB数据
scipy.io.savemat(f'{SAVE_DIR}plot_data_basic.mat', {
    'x' x.flatten(),
    't' t.flatten(),
    'X_grid' X_np,
    'T_grid' T_np,
    'psi_true' psi_np,
    'phi_true' phi_np,
    'psi_pred' psin1_np.reshape(psi_np.shape),
    'phi_pred' phin_np.reshape(phi_np.shape),
    'epochs_array' np.arange(epochs),
    'losses_total' np.array(losses_total),
    'losses_interior_1' np.array(losses_interior_1),
    'losses_interior_2' np.array(losses_interior_2),
    'losses_data_psi' np.array(losses_data_psi),
    'losses_data_phi' np.array(losses_data_phi),
    'lr_history' np.array(lr_history),
    'weight_history' np.array(weight_history),
    'grad_norm_history' np.array(grad_norm_history),
    'clearer_labels' clearer_labels
})

# 保存时间对比数据
time_indices = [41, 101, 141]
nx = psi_np.shape[1]
nt = psi_np.shape[0]
psin1_grid = psin1_np.reshape(nt, nx)
phin_grid = phin_np.reshape(nt, nx)

comparison_data = {}
for t_idx in time_indices
    x_values = X_np[t_idx, ] if len(X_np.shape)  1 else np.linspace(-1, 1, nx)
    
    comparison_data[f't{t_idx}_x'] = x_values
    comparison_data[f't{t_idx}_psi_true'] = psi_np[t_idx, ]
    comparison_data[f't{t_idx}_psi_pred'] = psin1_grid[t_idx, ]
    comparison_data[f't{t_idx}_phi_true'] = phi_np[t_idx, ]
    comparison_data[f't{t_idx}_phi_pred'] = phin_grid[t_idx, ]

scipy.io.savemat(f'{SAVE_DIR}plot_data_time_comparison.mat', comparison_data)

# 保存x=0处psi随时间变化
x_values = x.flatten()
x0_idx = np.abs(x_values).argmin()
psi_x0_true = psi_np[, x0_idx]
normalized_time = t.flatten()

t_for_pred = torch.tensor(normalized_time, dtype=torch.float32).reshape(-1, 1).to(device)
x0_tensor = torch.zeros_like(t_for_pred).to(device)
x0_input = torch.cat([t_for_pred, x0_tensor], dim=1)

with torch.no_grad()
    psi_x0_pred, _ = u(x0_input)

psi_x0_pred = psi_x0_pred.cpu().numpy().flatten()

scipy.io.savemat(f'{SAVE_DIR}plot_data_psi_x0_time.mat', {
    'time' normalized_time,
    'psi_x0_true' psi_x0_true,
    'psi_x0_pred' psi_x0_pred
})

# 保存t=0时psi随x变化
t0_idx = 0
psi_t0_true = psi_np[t0_idx, ]

x_for_pred = torch.tensor(x_values, dtype=torch.float32).reshape(-1, 1).to(device)
t0_tensor = torch.zeros_like(x_for_pred).to(device)
t0_input = torch.cat([t0_tensor, x_for_pred], dim=1)

with torch.no_grad()
    psi_t0_pred, _ = u(t0_input)

psi_t0_pred = psi_t0_pred.cpu().numpy().flatten()

scipy.io.savemat(f'{SAVE_DIR}plot_data_psi_t0_x.mat', {
    'x' x_values,
    'psi_t0_true' psi_t0_true,
    'psi_t0_pred' psi_t0_pred
})

# ===== 修复部分：保存采样数据 - 添加 .detach() =====
T_sampled_np = T_sampled.detach().cpu().numpy().flatten()
X_sampled_np = X_sampled.detach().cpu().numpy().flatten()

t_min = np.min(T_sampled_np)
t_max = np.max(T_sampled_np)
T_indices_sampled = TIME_START_INDEX + (TIME_END_INDEX - TIME_START_INDEX)  (T_sampled_np - t_min)  (t_max - t_min)

scipy.io.savemat(f'{SAVE_DIR}plot_data_sampling.mat', {
    'X_sampled' X_sampled_np,
    'T_sampled' T_sampled_np,
    'T_indices_sampled' T_indices_sampled,
    'sampling_rate' DATA_SAMPLING_RATE,
    'time_start_index' TIME_START_INDEX,
    'time_end_index' TIME_END_INDEX
})

# 保存自适应学习率数据
scipy.io.savemat(f'{SAVE_DIR}plot_data_adaptive_lr.mat', {
    'grad_norms_interior_1' np.array(grad_norms_interior_1),
    'grad_norms_interior_2' np.array(grad_norms_interior_2),
    'grad_norms_data_psi' np.array(grad_norms_data_psi),
    'grad_norms_data_phi' np.array(grad_norms_data_phi),
    'initial_weights' initial_weights,
    'final_weights' adaptive_weights.get_weights(),
    'best_loss' adaptive_lr_scheduler.best_loss,
    'wait_count' adaptive_lr_scheduler.wait,
    'no_improvement_count' adaptive_lr_scheduler.no_improvement_count,
    'patience' adaptive_lr_scheduler.patience,
    'decay_factor' adaptive_lr_scheduler.decay_factor,
    'window_size' adaptive_lr_scheduler.window_size,
    'min_improvement' adaptive_lr_scheduler.min_improvement
})

# ========== 绘制PSI对比图 ==========
for t_idx in time_indices
    x_values = X_np[t_idx, ] if len(X_np.shape)  1 else np.linspace(-1, 1, nx)
    psi_values = psi_np[t_idx, ]
    psin1_values = psin1_grid[t_idx, ]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_values, psin1_values, 'b-', linewidth=2, label='Prediction')
    ax.plot(x_values, psi_values, 'r--', linewidth=2, label='Numerical')
    ax.axhline(1, color='gray', linestyle='--')
    
    ax.set_xlabel(r'$hat{x}$', fontsize=16)
    ax.set_ylabel(r'$hat{psi}_1$', fontsize=16)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, .2, .4, .6, .8, 1.0])
    
    for spine in ax.spines.values()
        spine.set_visible(True)
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')
    ax.tick_params(axis='both', labelsize=14)
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.1), fontsize=14, framealpha=0.8, edgecolor='none')
    
    plt.tight_layout()
    plt.savefig(f'{SAVE_DIR}psin1_t{t_idx}.png', dpi=300, bbox_inches='tight')
    plt.close()

# ========== 绘制PHI对比图 ==========
for t_idx in time_indices
    x_values = X_np[t_idx, ] if len(X_np.shape)  1 else np.linspace(-1, 1, nx)
    phi_values = phi_np[t_idx, ]
    phin_values = phin_grid[t_idx, ]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_values, phin_values, 'b-', linewidth=2, label='Prediction')
    ax.plot(x_values, phi_values, 'r--', linewidth=2, label='Numerical')
    ax.axhline(0, color='gray', linestyle='--')
    
    ax.set_xlabel(r'$hat{x}$', fontsize=16)
    ax.set_ylabel(r'$hat{phi}_1$', fontsize=16)
    
    for spine in ax.spines.values()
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
    plt.savefig(f'{SAVE_DIR}phin1_t{t_idx}.png', dpi=300, bbox_inches='tight')
    plt.close()

# ========== PSI随时间变化图 (x=0) ==========
fig, ax = plt.subplots(figsize=(10, 6))
time_axis = np.arange(psi_np.shape[0])
ax.plot(time_axis, psi_x0_pred, 'b-', lw=2, label='Predicted solution')
ax.plot(time_axis, psi_x0_true, 'r--', lw=2, label='Numerical solution')

ax.set_xlim(0, 200)
ax.set_xticks([0, 50, 100, 150, 200])
ax.set_ylim(0, 0.5)
ax.set_yticks(np.linspace(0, 0.5, 6))

for spine in ax.spines.values()
    spine.set_visible(True)
ax.tick_params(axis='both', labelsize=16)
ax.set_xlabel(r'$hat{t}$', fontsize=18)
ax.set_ylabel(r'$hat{psi}_{s}$', fontsize=18)
ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.1), fontsize=14, framealpha=0.8, edgecolor='none')
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}psi_x0_time.png', dpi=300, bbox_inches='tight')
plt.close()

# ========== PSI随x变化图 (t=0) ==========
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x_values, psi_t0_pred, 'b-', lw=2, label='Predicted solution')
ax.plot(x_values, psi_t0_true, 'r--', lw=2, label='Numerical solution')

ax.set_xlim(-1.0, 1.0)
ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
ax.set_ylim(0, 1.05)
ax.set_yticks([0, .2, .4, .6, .8, 1.0])

for spine in ax.spines.values()
    spine.set_visible(True)
ax.tick_params(axis='both', labelsize=16)
ax.set_xlabel(r'$hat{x}$', fontsize=18)
ax.set_ylabel(r'$hat{psi}_1$', fontsize=18)
ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.1), fontsize=14, framealpha=0.8, edgecolor='none')
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}psi_t0_x.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 修改后的误差热力图（使用统一标尺 PSI_VMAX=0.002, PHI_VMAX=0.0035）
# ============================================================================

print(n + =60)
print(生成误差热力图...)
print(=60)

# 计算误差网格
psi_error_grid = np.abs(psi_np - psin1_grid)
phi_error_grid = np.abs(phi_np - phin_grid)

# 获取时间轴（使用原始时间步索引，从TIME_START_INDEX到TIME_END_INDEX）
time_steps = np.arange(TIME_START_INDEX, TIME_END_INDEX + 1)
x_values = x.flatten()

print(f误差网格形状 psi_error {psi_error_grid.shape}, phi_error {phi_error_grid.shape})
print(f时间步范围 {time_steps[0]} 到 {time_steps[-1]})
print(f空间点数 {len(x_values)})

# 选择要显示的时间步（每10步显示一个，总共约20个时间步）
step_interval = max(1, (len(time_steps) - 1)  20)
display_indices = np.arange(0, len(time_steps), step_interval)
display_time_steps = time_steps[display_indices]

print(f显示的时间步数 {len(display_time_steps)})

# 提取用于热力图的数据
psi_error_subset = psi_error_grid[display_indices, ]
phi_error_subset = phi_error_grid[display_indices, ]

# ===== 使用统一的固定标尺上限 =====
PSI_VMAX = 0.002   # 2e-3
PHI_VMAX = 0.0035  # 3.5e-3

print(fnψ误差统计)
print(f  最小值 {np.min(psi_error_subset).6e})
print(f  最大值 {np.max(psi_error_subset).6e})
print(f  平均值 {np.mean(psi_error_subset).6e})
print(f  统一上限 {PSI_VMAX.4f})

print(fnφ误差统计)
print(f  最小值 {np.min(phi_error_subset).6e})
print(f  最大值 {np.max(phi_error_subset).6e})
print(f  平均值 {np.mean(phi_error_subset).6e})
print(f  统一上限 {PHI_VMAX.4f})

# ===== 科学计数法格式化函数 =====
def scientific_format(x, pos)
    if x == 0
        return '0'
    return f'{x.1e}'

# ===== ψ误差热力图（精简版）=====
fig, ax = plt.subplots(figsize=(12, 6))

im = ax.imshow(psi_error_subset, aspect='auto', cmap='viridis',
               extent=[x_values[0], x_values[-1], len(display_indices)-0.5, -0.5],
               vmin=0, vmax=PSI_VMAX,
               interpolation='bilinear')

# 精简标题和轴标签
ax.set_title(r'$hat{psi}_1$', fontsize=16, fontweight='bold')
ax.set_xlabel(r'$hat{x}$', fontsize=14)
ax.set_ylabel(r'$t$', fontsize=14)

# y轴只显示0, 50, 100, 150, 200
y_positions = np.linspace(0, len(display_indices)-1, 5)
ax.set_yticks(y_positions)
ax.set_yticklabels(['0', '50', '100', '150', '200'], fontsize=12)

# x轴刻度
ax.set_xticks(np.linspace(-1, 1, 5))
ax.set_xticklabels([f'{-1.0.1f}', f'{-0.5.1f}', f'{0.0.1f}', f'{0.5.1f}', f'{1.0.1f}'], fontsize=12)

# 使用科学计数法显示colorbar
cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02, format=FuncFormatter(scientific_format))
cbar.ax.tick_params(labelsize=12)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}psi_error_heatmap.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(已保存 psi_error_heatmap.png)

# ===== φ误差热力图（精简版）=====
fig, ax = plt.subplots(figsize=(12, 6))

im = ax.imshow(phi_error_subset, aspect='auto', cmap='viridis',
               extent=[x_values[0], x_values[-1], len(display_indices)-0.5, -0.5],
               vmin=0, vmax=PHI_VMAX,
               interpolation='bilinear')

# 精简标题和轴标签
ax.set_title(r'$hat{phi}_1$', fontsize=16, fontweight='bold')
ax.set_xlabel(r'$hat{x}$', fontsize=14)
ax.set_ylabel(r'$t$', fontsize=14)

# y轴只显示0, 50, 100, 150, 200
y_positions = np.linspace(0, len(display_indices)-1, 5)
ax.set_yticks(y_positions)
ax.set_yticklabels(['0', '50', '100', '150', '200'], fontsize=12)

# x轴刻度
ax.set_xticks(np.linspace(-1, 1, 5))
ax.set_xticklabels([f'{-1.0.1f}', f'{-0.5.1f}', f'{0.0.1f}', f'{0.5.1f}', f'{1.0.1f}'], fontsize=12)

# 使用科学计数法显示colorbar
cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02, format=FuncFormatter(scientific_format))
cbar.ax.tick_params(labelsize=12)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}phi_error_heatmap.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(已保存 phi_error_heatmap.png)

# ===== 组合热力图 (ψ和φ并排) =====
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# ψ误差
im1 = ax1.imshow(psi_error_subset, aspect='auto', cmap='viridis',
                 extent=[x_values[0], x_values[-1], len(display_indices)-0.5, -0.5],
                 vmin=0, vmax=PSI_VMAX,
                 interpolation='bilinear')
ax1.set_title(r'$hat{psi}_1$', fontsize=16, fontweight='bold')
ax1.set_xlabel(r'$hat{x}$', fontsize=14)
ax1.set_ylabel(r'$t$', fontsize=14)

# y轴只显示0, 50, 100, 150, 200
y_positions = np.linspace(0, len(display_indices)-1, 5)
ax1.set_yticks(y_positions)
ax1.set_yticklabels(['0', '50', '100', '150', '200'], fontsize=12)
ax1.set_xticks(np.linspace(-1, 1, 5))
ax1.set_xticklabels([f'{-1.0.1f}', f'{-0.5.1f}', f'{0.0.1f}', f'{0.5.1f}', f'{1.0.1f}'], fontsize=12)
cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8, pad=0.02, format=FuncFormatter(scientific_format))
cbar1.ax.tick_params(labelsize=11)

# φ误差
im2 = ax2.imshow(phi_error_subset, aspect='auto', cmap='viridis',
                 extent=[x_values[0], x_values[-1], len(display_indices)-0.5, -0.5],
                 vmin=0, vmax=PHI_VMAX,
                 interpolation='bilinear')
ax2.set_title(r'$hat{phi}_1$', fontsize=16, fontweight='bold')
ax2.set_xlabel(r'$hat{x}$', fontsize=14)
ax2.set_ylabel(r'$t$', fontsize=14)

ax2.set_yticks(y_positions)
ax2.set_yticklabels(['0', '50', '100', '150', '200'], fontsize=12)
ax2.set_xticks(np.linspace(-1, 1, 5))
ax2.set_xticklabels([f'{-1.0.1f}', f'{-0.5.1f}', f'{0.0.1f}', f'{0.5.1f}', f'{1.0.1f}'], fontsize=12)
cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8, pad=0.02, format=FuncFormatter(scientific_format))
cbar2.ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}combined_error_heatmap.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(已保存 combined_error_heatmap.png)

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
ax1.set_title(r'$hat{psi}_1$ Error vs Time', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(time_steps, mean_phi_error, 'b-', lw=2, label='Mean Error')
ax2.plot(time_steps, max_phi_error, 'r--', lw=2, label='Max Error', alpha=0.7)
ax2.set_xlabel('Time Step', fontsize=14)
ax2.set_ylabel('Absolute Error', fontsize=14)
ax2.set_title(r'$hat{phi}_1$ Error vs Time', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}error_vs_time.png', dpi=300, bbox_inches='tight')
plt.close()
print(已保存 error_vs_time.png)

# ===== 保存误差数据到MATLAB文件 =====
scipy.io.savemat(f'{SAVE_DIR}error_data.mat', {
    'time_steps' time_steps,
    'x_values' x_values,
    'psi_error_grid' psi_error_grid,
    'phi_error_grid' phi_error_grid,
    'mean_psi_error' mean_psi_error,
    'mean_phi_error' mean_phi_error,
    'max_psi_error' max_psi_error,
    'max_phi_error' max_phi_error,
    'psi_vmax' PSI_VMAX,
    'phi_vmax' PHI_VMAX,
    'psi_pred' psin1_grid,
    'phi_pred' phin_grid,
    'psi_true' psi_np,
    'phi_true' phi_np
})
print(已保存 error_data.mat)

end_time = time.time()
print(=60)
print(训练完成！)
print(f总训练时间 {end_time - start_time.2f} 秒)
print(f处理的时间范围 索引 {TIME_START_INDEX} 到 {TIME_END_INDEX})
print(f数据采样率 {DATA_SAMPLING_RATE100.1f}%)
print(f所有结果已保存至文件夹 {SAVE_DIR})
print(nSOAP优化器配置)
print(- 学习率 3e-4 (初始) → 1e-6 (最小))
print(- 学习率调度 余弦退火 + 自适应调整)
print(- Beta参数 (0.95, 0.95))
print(- 权重衰减 0.01)
print(- 预处理频率 每10步一次)
print(- 自适应权重 启用)
print(f- 初始权重 {initial_weights})
print(f- 最终权重 {adaptive_weights.get_weights()})
print(n自适应学习率调度器配置)
print(- 耐心值 5000轮)
print(- 衰减因子 0.5)
print(- 窗口大小 2000轮)
print(- 最小改善阈值 1%)
print(f- 最终最佳损失 {adaptive_lr_scheduler.best_loss.6f})
print(f- 无改善计数 {adaptive_lr_scheduler.no_improvement_count})
print(n生成的图片文件)
print(- sampling_distribution_0.02.png)
print(- weight_changes.png)
print(- gradient_norm.png)
print(- individual_gradient.png)
print(- individual_log_gradient.png)
print(- loss_lr_weight.png)
print(- psin1_t41.png, psin1_t101.png, psin1_t141.png)
print(- phin1_t41.png, phin1_t101.png, phin1_t141.png)
print(- psi_x0_time.png)
print(- psi_t0_x.png)
print(n热力图图片（使用统一标尺 PSI_VMAX=0.002, PHI_VMAX=0.0035）：)
print(- psi_error_heatmap.png (ψ误差热力图 - 精简版))
print(- phi_error_heatmap.png (φ误差热力图 - 精简版))
print(- combined_error_heatmap.png (组合误差热力图 - 精简版))
print(- error_vs_time.png (误差随时间变化))
print(n新增的数据文件)
print(- error_data.mat (误差热力图数据))
print(=60)