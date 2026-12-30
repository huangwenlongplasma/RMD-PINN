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

sys.path.insert(0, '/xs/new/soap')

import soap
from soap import SOAP

import torch.optim.lr_scheduler as lr_scheduler
from scipy.interpolate import griddata

SAVE_DIR = 'zsy'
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

        plt.savefig(f'{SAVE_DIR}/2lastsampling_distribution_{DATA_SAMPLING_RATE:.2f}.pdf',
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
    sys.exit(1)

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

opt = SOAP(u.parameters(), lr=6e-4, betas=(0.95, 0.95), weight_decay=0.01, precondition_frequency=10)

scheduler = lr_scheduler.CosineAnnealingLR(opt, T_max=100000, eta_min=3e-7)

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

class AdaptiveWeights:
    def __init__(self, num_losses, initial_weights=None, alpha=0.1, eps=1e-10):
        if initial_weights is None:
            initial_weights = [1.0] * num_losses
        
        self.weights = torch.tensor(initial_weights, device=device, requires_grad=False)
        self.loss_history = torch.ones(num_losses, device=device)
        self.alpha = alpha
        self.eps = eps
    
    def update(self, current_losses):
        current_losses = torch.tensor(current_losses, device=device)
        
        self.loss_history = (1 - self.alpha) * self.loss_history + self.alpha * current_losses
        
        inverse_losses = 1.0 / (self.loss_history + self.eps)
        
        normalized_weights = inverse_losses / (torch.sum(inverse_losses) / len(inverse_losses))
        
        self.weights = normalized_weights
        
        return self.weights
    
    def get_weights(self):
        return self.weights.detach().cpu().numpy()

clearer_labels = [
    'Psi PDE Loss',
    'Phi PDE Loss',
    'Psi Data Loss',
    'Phi Data Loss'
]

loss_names = clearer_labels

initial_weights = [1.0, 1.0, 1.0, 1.0]
adaptive_weights = AdaptiveWeights(len(loss_names), initial_weights=initial_weights, alpha=0.2)

weight_history = []
lr_history = []
grad_norm_history = []

grad_norms_interior_1 = []
grad_norms_interior_2 = []
grad_norms_data_psi = []
grad_norms_data_phi = []

losses_total = []
losses_interior_1 = []
losses_interior_2 = []
losses_data_psi = []
losses_data_phi = []

print(f"开始训练，时间范围: {TIME_START_INDEX}-{TIME_END_INDEX}，总epoch数: {epochs}，采样率: {DATA_SAMPLING_RATE*100:.1f}%")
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
    
    if i % 100 == 0 or i < 10:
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
    
    if i % 500 == 0:
        weights = adaptive_weights.update(current_losses)
    else:
        weights = adaptive_weights.weights
    
    weight_history.append(adaptive_weights.get_weights())
    
    l = weights[0] * l1 + weights[1] * l2 + weights[2] * l3 + weights[3] * l4
    
    l.backward()
    
    total_norm = 0
    for p in u.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    grad_norm_history.append(total_norm)
    
    opt.step()
    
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
        
        current_time = time.time()
        elapsed_time = current_time - start_time
        print(f"已经过时间: {elapsed_time:.2f} 秒, {elapsed_time/60:.2f} 分钟, {elapsed_time/3600:.2f} 小时")

np.savetxt(f'{SAVE_DIR}/weight_history2last.txt', np.array(weight_history))
np.savetxt(f'{SAVE_DIR}/lr_history2last.txt', np.array(lr_history))
np.savetxt(f'{SAVE_DIR}/grad_norm_history2last.txt', np.array(grad_norm_history))

np.savetxt(f'{SAVE_DIR}/grad_norm_l12last.txt', np.array(grad_norms_interior_1))
np.savetxt(f'{SAVE_DIR}/grad_norm_l22last.txt', np.array(grad_norms_interior_2))
np.savetxt(f'{SAVE_DIR}/grad_norm_l32last.txt', np.array(grad_norms_data_psi))
np.savetxt(f'{SAVE_DIR}/grad_norm_l42last.txt', np.array(grad_norms_data_phi))

np.savetxt(f'{SAVE_DIR}/losses_total2last.txt', losses_total)
np.savetxt(f'{SAVE_DIR}/losses_l12last.txt', losses_interior_1)
np.savetxt(f'{SAVE_DIR}/losses_l22last.txt', losses_interior_2)
np.savetxt(f'{SAVE_DIR}/losses_l32last.txt', losses_data_psi)
np.savetxt(f'{SAVE_DIR}/losses_l42last.txt', losses_data_phi)

plt.figure(figsize=(10, 6))
weight_history_np = np.array(weight_history)
for i in range(len(clearer_labels)):
    plt.plot(range(epochs), weight_history_np[:, i], label=clearer_labels[i])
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
plt.savefig(f'{SAVE_DIR}/weight2last.pdf', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 6))
plt.semilogy(range(epochs), grad_norm_history)
plt.xlabel('Epoch')
plt.ylabel('Gradient Norm')
plt.title(f'Total Gradient Norm (Sampling Rate: {DATA_SAMPLING_RATE*100:.1f}%)')
plt.ticklabel_format(axis='x', style='sci', scilimits=(0,0))
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/gradient2last.pdf', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(15, 10))

epochs_l1, norms_l1 = zip(*grad_norms_interior_1)
epochs_l2, norms_l2 = zip(*grad_norms_interior_2)
epochs_l3, norms_l3 = zip(*grad_norms_data_psi)
epochs_l4, norms_l4 = zip(*grad_norms_data_phi)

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
plt.savefig(f'{SAVE_DIR}/individual_gradient2last.pdf', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 6))
plt.yscale('log')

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
plt.savefig(f'{SAVE_DIR}/individual_log2last.pdf', dpi=300, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(10, 6))
plt.plot(range(epochs), lr_history, 'k-')
plt.xlabel('Epoch')
plt.ylabel('Learning Rate')
plt.title('Cosine Annealing Learning Rate Schedule')
plt.ticklabel_format(axis='x', style='sci', scilimits=(0,0))
plt.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/learning_rate2last.pdf', dpi=300, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(10, 6))

ymin = min([loss for losses in [losses_interior_1, losses_interior_2, losses_data_psi, losses_data_phi] for loss in losses])
ymin = 0

ax.plot(range(epochs), losses_interior_1, 'b-', label=clearer_labels[0])
ax.plot(range(epochs), losses_interior_2, 'orange', label=clearer_labels[1])
ax.plot(range(epochs), losses_data_psi, 'yellow', label=clearer_labels[2])
ax.plot(range(epochs), losses_data_phi, 'cyan', label=clearer_labels[3])

ax.set_ylim(ymin, None)

ax.set_xlim(0, epochs-1)

ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('Losses for Different Terms')

for spine in ax.spines.values():
    spine.set_visible(True)

ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')

ax.spines['bottom'].set_bounds(0, epochs-1)
ax.spines['left'].set_bounds(0, ax.get_ylim()[1])

xt = [0]
xt.extend([epochs//5, 2*epochs//5, 3*epochs//5, 4*epochs//5, epochs-1])
ax.set_xticks(xt)

ymax = ax.get_ylim()[1]
yticks = np.linspace(0, ymax, 7)
ax.set_yticks(yticks)

ax.ticklabel_format(axis='x', style='sci', scilimits=(0,0))

ax.legend(
    loc='upper right',
    bbox_to_anchor=(1.0, 1.0),
    fontsize=8,
    framealpha=0.8,
    edgecolor='none',
    ncol=2
)

ax.margins(y=0)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/loss2last.pdf', dpi=300, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(10, 6))

actual_epochs = len(losses_interior_1)

ax.plot(range(actual_epochs), losses_interior_1, color='#8B4513', label='ψ Loss')
ax.plot(range(actual_epochs), losses_interior_2, color='#006400', label='φ Loss')
ax.plot(range(actual_epochs), losses_data_psi, color='#00008B', label='Data ψ Loss')
ax.plot(range(actual_epochs), losses_data_phi, color='#FFD700', label='Data φ Loss')

ax.set_yscale('log')

y_max = 10
y_min = 1e-11
ax.set_ylim(y_min, y_max)

ax.set_xlim(0, actual_epochs)

custom_yticks = [1e-11, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1e1]
ax.set_yticks(custom_yticks)
ax.set_yticklabels(['$10^{-11}$', '$10^{-9}$', '$10^{-7}$', '$10^{-5}$', '$10^{-3}$', '$10^{-1}$', '$10^{1}$'])

ax.set_xlabel('Epoch',  fontsize=18)
ax.set_ylabel('Loss', fontsize=18)

for spine in ax.spines.values():
    spine.set_visible(True)

ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')

ax.spines['bottom'].set_bounds(0, actual_epochs)
ax.spines['left'].set_bounds(y_min, y_max)
ax.tick_params(axis='both', labelsize=18)

if actual_epochs <= 20:
    x_ticks = np.arange(0, actual_epochs + 1, 1)
else:
    x_ticks = np.linspace(0, actual_epochs, 6, dtype=int)

ax.set_xticks(x_ticks)

if actual_epochs > 1000:
    from matplotlib.ticker import FuncFormatter
    
    def scientific_formatter(x, pos):
        if x <= 0 or np.isclose(x, 0):
             return '0'
        power = int(np.floor(np.log10(x)))
        if power == 0:
            return f'{int(x)}'
        return f'$10^{{{power}}}$'
    
    formatter = FuncFormatter(scientific_formatter)
    ax.xaxis.set_major_formatter(formatter)

ax.legend(
    loc='upper right',
    bbox_to_anchor=(1.0, 1.0),
    fontsize=14,
    framealpha=0.8,
    edgecolor='none',
    ncol=2
)

ax.margins(y=0)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/loss_2.pdf', dpi=300, bbox_inches='tight')
plt.close()

X_star = torch.hstack((T.flatten()[:, None], X.flatten()[:, None]))
with torch.no_grad():
    psin1, phin = u(X_star)

psi_np = psi.cpu().detach().numpy() if torch.is_tensor(psi) else psi
phi_np = phi.cpu().detach().numpy() if torch.is_tensor(phi) else phi
psin1_np = psin1.cpu().detach().numpy() if torch.is_tensor(psin1) else psin1
phin_np = phin.cpu().detach().numpy() if torch.is_tensor(phin) else phin
X_np = X.cpu().detach().numpy() if torch.is_tensor(X) else X
T_np = T.cpu().detach().numpy() if torch.is_tensor(T) else T

print("Data Shapes:")
print("psi_np shape:", psi_np.shape)
print("phi_np shape:", phi_np.shape)
print("psin1_np shape:", psin1_np.shape)
print("phin_np shape:", phin_np.shape)
print("X_np shape:", X_np.shape)
print("T_np shape:", T_np.shape)

nx = psi_np.shape[1]
nt = psi_np.shape[0]

psin1_grid = psin1_np.reshape(nt, nx)
phin_grid = phin_np.reshape(nt, nx)

t_idx_41 = 41
x_values = X_np[t_idx_41, :] if len(X_np.shape) > 1 else np.linspace(-1, 1, nx)
psi_values_t41 = psi_np[t_idx_41, :]
phi_values_t41 = phi_np[t_idx_41, :]
psin1_values_t41 = psin1_grid[t_idx_41, :]
phin_values_t41 = phin_grid[t_idx_41, :]

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(x_values, psin1_values_t41, 'b-', linewidth=2, label='Prediction')
ax.plot(x_values, psi_values_t41, 'r--', linewidth=2, label='Numerical')
ax.axhline(1, color='gray', linestyle='--')

ax.set_xlabel(r'$\hat{x}$',  fontsize=16)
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

ax.legend(loc='lower right',
          bbox_to_anchor=(1.0, 0.1),
          fontsize=14,
          framealpha=0.8,
          edgecolor='none')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/psin2_l41.pdf', dpi=300, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(x_values, phin_values_t41, 'b-', linewidth=2, label='Prediction')
ax.plot(x_values, phi_values_t41, 'r--', linewidth=2, label='Numerical')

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

t_idx_101 = 101
x_values = X_np[t_idx_101, :] if len(X_np.shape) > 1 else np.linspace(-1, 1, nx)
psi_values_t101 = psi_np[t_idx_101, :]
phi_values_t101 = phi_np[t_idx_101, :]
psin1_values_t101 = psin1_grid[t_idx_101, :]
phin_values_t101 = phin_grid[t_idx_101, :]

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(x_values, psin1_values_t101, 'b-', linewidth=2, label='Prediction')
ax.plot(x_values, psi_values_t101, 'r--', linewidth=2, label='Numerical')
ax.axhline(1, color='gray', linestyle='--')

ax.set_xlabel(r'$\hat{x}$',  fontsize=16)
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

ax.legend(loc='lower right',
          bbox_to_anchor=(1.0, 0.1),
          fontsize=14,
          framealpha=0.8,
          edgecolor='none')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/psin2_l101.pdf', dpi=300, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(x_values, phin_values_t101, 'b-', linewidth=2, label='Prediction')
ax.plot(x_values, phi_values_t101, 'r--', linewidth=2, label='Numerical')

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

t_idx_141 = 141
x_values = X_np[t_idx_141, :] if len(X_np.shape) > 1 else np.linspace(-1, 1, nx)
psi_values_t141 = psi_np[t_idx_141, :]
phi_values_t141 = phi_np[t_idx_141, :]
psin1_values_t141 = psin1_grid[t_idx_141, :]
phin_values_t141 = phin_grid[t_idx_141, :]

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(x_values, psin1_values_t141, 'b-', linewidth=2, label='Prediction')
ax.plot(x_values, psi_values_t141, 'r--', linewidth=2, label='Numerical')
ax.axhline(1, color='gray', linestyle='--')

ax.set_xlabel(r'$\hat{x}$',  fontsize=16)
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

ax.legend(loc='lower right',
          bbox_to_anchor=(1.0, 0.1),
          fontsize=14,
          framealpha=0.8,
          edgecolor='none')

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/psin2_l141.pdf', dpi=300, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(x_values, phin_values_t141, 'b-', linewidth=2, label='Prediction')
ax.plot(x_values, phi_values_t141, 'r--', linewidth=2, label='Numerical')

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

x_values = x.flatten()
x0_idx = np.abs(x_values).argmin()

psi_x0_true = psi_np[:, x0_idx]

time_axis = np.arange(psi_np.shape[0])

normalized_time = t.flatten()
t_for_pred = torch.tensor(normalized_time, dtype=torch.float32).reshape(-1, 1).to(device)
x0_tensor = torch.zeros_like(t_for_pred).to(device)
x0_input = torch.cat([t_for_pred, x0_tensor], dim=1)

with torch.no_grad():
    psi_x0_pred, _ = u(x0_input)

psi_x0_pred = psi_x0_pred.cpu().numpy().flatten()

fig, ax = plt.subplots(figsize=(10, 6))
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
plt.savefig(f'{SAVE_DIR}/psi_x2time.pdf', dpi=300, bbox_inches='tight')
plt.close()

psin1_reshape = psin1.reshape(psi.shape).to(device)
phin_reshape = phin.reshape(phi.shape).to(device)

relative_error_psi = torch.norm(psi - psin1_reshape, 2).item() / torch.norm(psi, 2).item()
print('Relative Error psi: %e' % (relative_error_psi))

mean_abs_error_psi = torch.mean(torch.abs(psi - psin1_reshape)).item()
print('Mean Absolute Error psi: %e' % (mean_abs_error_psi))

relative_error_phi = torch.norm(phi - phin_reshape, 2).item() / torch.norm(phi, 2).item()
print('Relative Error phi: %e' % (relative_error_phi))

mean_abs_error_phi = torch.mean(torch.abs(phi - phin_reshape)).item()
print('Mean Absolute Error phi: %e' % (mean_abs_error_phi))

np.savetxt(f'{SAVE_DIR}/losses_total.txt', losses_total)
np.savetxt(f'{SAVE_DIR}/losses_interior_1.txt', losses_interior_1)
np.savetxt(f'{SAVE_DIR}/losses_interior_2.txt', losses_interior_2)
np.savetxt(f'{SAVE_DIR}/losses_data_psi.txt', losses_data_psi)
np.savetxt(f'{SAVE_DIR}/losses_data_phi.txt', losses_data_phi)

np.savetxt(f'{SAVE_DIR}/lr_history.txt', lr_history)

np.savetxt(f'{SAVE_DIR}/weight_history.txt', np.array(weight_history))

np.savetxt(f'{SAVE_DIR}/grad_norm_history.txt', np.array(grad_norm_history))

np.savetxt(f'{SAVE_DIR}/grad_norm_l1.txt', np.array(grad_norms_interior_1))
np.savetxt(f'{SAVE_DIR}/grad_norm_l2.txt', np.array(grad_norms_interior_2))
np.savetxt(f'{SAVE_DIR}/grad_norm_l3.txt', np.array(grad_norms_data_psi))
np.savetxt(f'{SAVE_DIR}/grad_norm_l4.txt', np.array(grad_norms_data_phi))

config_data = {
    'epochs': epochs,
    'learning_rate_initial': 3e-4,
    'learning_rate_min': 3e-7,
    'time_start_index': TIME_START_INDEX,
    'time_end_index': TIME_END_INDEX,
    'data_sampling_rate': DATA_SAMPLING_RATE,
    'cosine_annealing_T_max': 100000,
    'optimizer': 'SOAP',
    'betas': [0.95, 0.95],
    'weight_decay': 0.01,
    'precondition_frequency': 10,
    'initial_weights': initial_weights,
    'adaptive_weights_alpha': 0.2
}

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

print("\n" + "="*60)
print("生成误差热力图...")
print("="*60)

psi_error_grid = np.abs(psi_np - psin1_grid)
phi_error_grid = np.abs(phi_np - phin_grid)

time_steps = np.arange(TIME_START_INDEX, TIME_END_INDEX + 1)
x_values = x.flatten()

print(f"误差网格形状: psi_error: {psi_error_grid.shape}, phi_error: {phi_error_grid.shape}")
print(f"时间步范围: {time_steps[0]} 到 {time_steps[-1]}")
print(f"空间点数: {len(x_values)}")

step_interval = max(1, (len(time_steps) - 1) // 20)
display_indices = np.arange(0, len(time_steps), step_interval)
display_time_steps = time_steps[display_indices]

print(f"显示的时间步数: {len(display_time_steps)}")

psi_error_subset = psi_error_grid[display_indices, :]
phi_error_subset = phi_error_grid[display_indices, :]

PSI_VMAX = 0.002
PHI_VMAX = 0.0035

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

def scientific_format(x, pos):
    if x == 0:
        return '0'
    return f'{x:.1e}'

fig, ax = plt.subplots(figsize=(12, 6))

im = ax.imshow(psi_error_subset, aspect='auto', cmap='viridis',
               extent=[x_values[0], x_values[-1], len(display_indices)-0.5, -0.5],
               vmin=0, vmax=PSI_VMAX,
               interpolation='bilinear')

ax.set_title(r'$\hat{\psi}_1$', fontsize=16, fontweight='bold')
ax.set_xlabel(r'$\hat{x}$', fontsize=14)
ax.set_ylabel(r'$t$', fontsize=14)

y_positions = np.linspace(0, len(display_indices)-1, 5)
ax.set_yticks(y_positions)
ax.set_yticklabels(['0', '50', '100', '150', '200'], fontsize=12)

ax.set_xticks(np.linspace(-1, 1, 5))
ax.set_xticklabels([f'{-1.0:.1f}', f'{-0.5:.1f}', f'{0.0:.1f}', f'{0.5:.1f}', f'{1.0:.1f}'], fontsize=12)

cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02, format=FuncFormatter(scientific_format))
cbar.ax.tick_params(labelsize=12)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/psi_error_heatmap.pdf', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("已保存: psi_error_heatmap.pdf")

fig, ax = plt.subplots(figsize=(12, 6))

im = ax.imshow(phi_error_subset, aspect='auto', cmap='viridis',
               extent=[x_values[0], x_values[-1], len(display_indices)-0.5, -0.5],
               vmin=0, vmax=PHI_VMAX,
               interpolation='bilinear')

ax.set_title(r'$\hat{\phi}_1$', fontsize=16, fontweight='bold')
ax.set_xlabel(r'$\hat{x}$', fontsize=14)
ax.set_ylabel(r'$t$', fontsize=14)

y_positions = np.linspace(0, len(display_indices)-1, 5)
ax.set_yticks(y_positions)
ax.set_yticklabels(['0', '50', '100', '150', '200'], fontsize=12)

ax.set_xticks(np.linspace(-1, 1, 5))
ax.set_xticklabels([f'{-1.0:.1f}', f'{-0.5:.1f}', f'{0.0:.1f}', f'{0.5:.1f}', f'{1.0:.1f}'], fontsize=12)

cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02, format=FuncFormatter(scientific_format))
cbar.ax.tick_params(labelsize=12)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/phi_error_heatmap.pdf', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("已保存: phi_error_heatmap.pdf")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

im1 = ax1.imshow(psi_error_subset, aspect='auto', cmap='viridis',
                 extent=[x_values[0], x_values[-1], len(display_indices)-0.5, -0.5],
                 vmin=0, vmax=PSI_VMAX,
                 interpolation='bilinear')
ax1.set_title(r'$\hat{\psi}_1$', fontsize=16, fontweight='bold')
ax1.set_xlabel(r'$\hat{x}$', fontsize=14)
ax1.set_ylabel(r'$t$', fontsize=14)

y_positions = np.linspace(0, len(display_indices)-1, 5)
ax1.set_yticks(y_positions)
ax1.set_yticklabels(['0', '50', '100', '150', '200'], fontsize=12)
ax1.set_xticks(np.linspace(-1, 1, 5))
ax1.set_xticklabels([f'{-1.0:.1f}', f'{-0.5:.1f}', f'{0.0:.1f}', f'{0.5:.1f}', f'{1.0:.1f}'], fontsize=12)
cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8, pad=0.02, format=FuncFormatter(scientific_format))
cbar1.ax.tick_params(labelsize=11)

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

end_time = time.time()
total_time = end_time - start_time
print("训练完成！")
print(f"总训练时间: {total_time:.2f} 秒, {total_time/60:.2f} 分钟, {total_time/3600:.2f} 小时")
print(f"处理的时间范围: 索引 {TIME_START_INDEX} 到 {TIME_END_INDEX}")
print(f"数据采样率: {DATA_SAMPLING_RATE*100:.1f}%")
print(f"所有结果已保存至文件夹: {SAVE_DIR}")
