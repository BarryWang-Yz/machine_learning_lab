"""
L1/L2 正则化对权重向量影响的可视化实验

L1 正则化 (Lasso): 损失函数 + λ * Σ|w|
L2 正则化 (Ridge): 损失函数 + λ * Σw²

关键区别:
- L1 倾向于产生稀疏解（部分权重变为0），适合特征选择
- L2 倾向于让所有权重都变小但非零，防止过拟合
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso, Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_regression

plt.rcParams['font.size'] = 10
plt.rcParams['figure.figsize'] = (14, 10)


def generate_data(n_samples=100, n_features=20, n_informative=5, noise=10):
    """生成回归数据，只有部分特征是有用的"""
    X, y, true_coef = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        noise=noise,
        coef=True,
        random_state=42
    )
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    return X, y, true_coef


def train_models(X, y, alphas):
    """训练不同正则化强度的模型"""
    results = {
        'no_reg': {'weights': []},
        'l1': {'weights': []},
        'l2': {'weights': []}
    }
    
    lr = LinearRegression()
    lr.fit(X, y)
    results['no_reg']['weights'] = lr.coef_
    
    for alpha in alphas:
        lasso = Lasso(alpha=alpha, max_iter=10000)
        lasso.fit(X, y)
        results['l1']['weights'].append(lasso.coef_.copy())
        
        ridge = Ridge(alpha=alpha)
        ridge.fit(X, y)
        results['l2']['weights'].append(ridge.coef_.copy())
    
    return results


def visualize_weight_comparison(results, alphas, true_coef):
    """可视化权重对比"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    n_features = len(true_coef)
    x_pos = np.arange(n_features)
    
    ax = axes[0, 0]
    ax.bar(x_pos, true_coef, alpha=0.7, color='green')
    ax.set_title('True Coefficients (Ground Truth)')
    ax.set_xlabel('Feature Index')
    ax.set_ylabel('Weight Value')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    ax = axes[0, 1]
    ax.bar(x_pos, results['no_reg']['weights'], alpha=0.7, color='blue')
    ax.set_title('No Regularization (OLS)')
    ax.set_xlabel('Feature Index')
    ax.set_ylabel('Weight Value')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    alpha_idx = len(alphas) // 2
    selected_alpha = alphas[alpha_idx]
    
    ax = axes[0, 2]
    width = 0.35
    ax.bar(x_pos - width/2, results['l1']['weights'][alpha_idx], width, 
           alpha=0.7, color='red', label='L1 (Lasso)')
    ax.bar(x_pos + width/2, results['l2']['weights'][alpha_idx], width, 
           alpha=0.7, color='orange', label='L2 (Ridge)')
    ax.set_title(f'L1 vs L2 (α={selected_alpha})')
    ax.set_xlabel('Feature Index')
    ax.set_ylabel('Weight Value')
    ax.legend()
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    ax = axes[1, 0]
    l1_weights = np.array(results['l1']['weights'])
    for i in range(n_features):
        ax.plot(alphas, l1_weights[:, i], alpha=0.5)
    ax.set_xscale('log')
    ax.set_title('L1 (Lasso): Weight Paths')
    ax.set_xlabel('Alpha (Regularization Strength)')
    ax.set_ylabel('Weight Value')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    ax = axes[1, 1]
    l2_weights = np.array(results['l2']['weights'])
    for i in range(n_features):
        ax.plot(alphas, l2_weights[:, i], alpha=0.5)
    ax.set_xscale('log')
    ax.set_title('L2 (Ridge): Weight Paths')
    ax.set_xlabel('Alpha (Regularization Strength)')
    ax.set_ylabel('Weight Value')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    ax = axes[1, 2]
    l1_sparsity = [(np.abs(w) < 1e-5).sum() / len(w) * 100 for w in results['l1']['weights']]
    l2_sparsity = [(np.abs(w) < 1e-5).sum() / len(w) * 100 for w in results['l2']['weights']]
    ax.plot(alphas, l1_sparsity, 'r-o', label='L1 (Lasso)', markersize=4)
    ax.plot(alphas, l2_sparsity, 'orange', marker='s', label='L2 (Ridge)', markersize=4)
    ax.set_xscale('log')
    ax.set_title('Sparsity: % of Zero Weights')
    ax.set_xlabel('Alpha (Regularization Strength)')
    ax.set_ylabel('Percentage of Zero Weights')
    ax.legend()
    ax.set_ylim(-5, 105)
    
    plt.tight_layout()
    plt.savefig('regularization_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()


def visualize_l1_l2_geometry():
    """可视化L1和L2正则化的几何解释"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    theta = np.linspace(0, 2*np.pi, 100)
    
    ax = axes[0]
    w1_l1 = np.concatenate([np.linspace(0, 1, 25), np.linspace(1, 0, 25), 
                            np.linspace(0, -1, 25), np.linspace(-1, 0, 25)])
    w2_l1 = np.concatenate([np.linspace(1, 0, 25), np.linspace(0, -1, 25), 
                            np.linspace(-1, 0, 25), np.linspace(0, 1, 25)])
    ax.plot(w1_l1, w2_l1, 'r-', linewidth=2, label='L1 constraint: |w1|+|w2|=1')
    ax.fill(w1_l1, w2_l1, alpha=0.2, color='red')
    
    center = (0.8, 0.6)
    for r in [0.3, 0.5, 0.7, 0.9]:
        circle_x = center[0] + r * np.cos(theta)
        circle_y = center[1] + r * np.sin(theta)
        ax.plot(circle_x, circle_y, 'b--', alpha=0.5, linewidth=1)
    ax.plot(center[0], center[1], 'b*', markersize=10, label='Loss minimum')
    
    ax.plot(0, 1, 'go', markersize=12, label='L1 solution (sparse!)')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel('w1')
    ax.set_ylabel('w2')
    ax.set_title('L1 Regularization Geometry\n(Diamond touches axis → sparse solution)')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_aspect('equal')
    
    ax = axes[1]
    w1_l2 = np.cos(theta)
    w2_l2 = np.sin(theta)
    ax.plot(w1_l2, w2_l2, 'orange', linewidth=2, label='L2 constraint: w1²+w2²=1')
    ax.fill(w1_l2, w2_l2, alpha=0.2, color='orange')
    
    for r in [0.3, 0.5, 0.7, 0.9]:
        circle_x = center[0] + r * np.cos(theta)
        circle_y = center[1] + r * np.sin(theta)
        ax.plot(circle_x, circle_y, 'b--', alpha=0.5, linewidth=1)
    ax.plot(center[0], center[1], 'b*', markersize=10, label='Loss minimum')
    
    angle = np.arctan2(center[1], center[0])
    ax.plot(np.cos(angle), np.sin(angle), 'go', markersize=12, label='L2 solution (not sparse)')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel('w1')
    ax.set_ylabel('w2')
    ax.set_title('L2 Regularization Geometry\n(Circle rarely touches axis → dense solution)')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig('regularization_geometry.png', dpi=150, bbox_inches='tight')
    plt.show()


def main():
    print("=" * 60)
    print("L1/L2 正则化实验")
    print("=" * 60)
    
    print("\n1. 生成数据 (20个特征，只有5个是真正有用的)...")
    X, y, true_coef = generate_data(n_samples=100, n_features=20, n_informative=5)
    
    print(f"   真实系数中非零的数量: {np.sum(np.abs(true_coef) > 1e-5)}")
    
    print("\n2. 训练不同正则化强度的模型...")
    alphas = np.logspace(-3, 2, 20)
    results = train_models(X, y, alphas)
    
    print("\n3. 可视化权重对比...")
    visualize_weight_comparison(results, alphas, true_coef)
    
    print("\n4. 可视化L1/L2的几何解释...")
    visualize_l1_l2_geometry()
    
    print("\n" + "=" * 60)
    print("关键发现:")
    print("=" * 60)
    print("- L1 (Lasso): 随着正则化强度增加，权重会直接变为0 (稀疏)")
    print("- L2 (Ridge): 权重会逐渐变小，但很少完全为0")
    print("- 几何上: L1的菱形约束区域更容易在坐标轴上相切")
    print("         L2的圆形约束区域很少正好在坐标轴上相切")
    print("=" * 60)


if __name__ == "__main__":
    main()
