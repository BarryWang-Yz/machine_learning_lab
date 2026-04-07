"""
激活函数对比实验

本实验对比以下激活函数:
- 无激活函数 (线性)
- Sigmoid: σ(x) = 1 / (1 + e^(-x))
- Tanh: tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
- ReLU: max(0, x)

关键概念:
- 激活函数引入非线性，使神经网络能够学习复杂模式
- 没有激活函数，多层网络等价于单层线性变换
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.size'] = 10
plt.rcParams['figure.figsize'] = (14, 10)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def linear(x):
    return x

def linear_derivative(x):
    return np.ones_like(x)


ACTIVATIONS = {
    'none': {'func': linear, 'deriv': linear_derivative, 'color': 'gray', 'name': 'No Activation (Linear)'},
    'sigmoid': {'func': sigmoid, 'deriv': sigmoid_derivative, 'color': 'blue', 'name': 'Sigmoid'},
    'tanh': {'func': tanh, 'deriv': tanh_derivative, 'color': 'green', 'name': 'Tanh'},
    'relu': {'func': relu, 'deriv': relu_derivative, 'color': 'red', 'name': 'ReLU'},
}


def visualize_activation_functions():
    """可视化各激活函数及其导数"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.linspace(-5, 5, 200)
    
    ax = axes[0]
    for key, act in ACTIVATIONS.items():
        ax.plot(x, act['func'](x), color=act['color'], linewidth=2, label=act['name'])
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('x')
    ax.set_ylabel('f(x)')
    ax.set_title('Activation Functions')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-2, 2)
    
    ax = axes[1]
    for key, act in ACTIVATIONS.items():
        ax.plot(x, act['deriv'](x), color=act['color'], linewidth=2, label=act['name'])
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('x')
    ax.set_ylabel("f'(x)")
    ax.set_title('Derivatives (Gradients)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.5, 1.5)
    
    plt.tight_layout()
    plt.savefig('activation_functions.png', dpi=150, bbox_inches='tight')
    plt.show()


class SimpleNeuralNetwork:
    """简单的两层神经网络，用于对比不同激活函数"""
    
    def __init__(self, input_size, hidden_size, output_size, activation='sigmoid'):
        self.activation_name = activation
        self.activation = ACTIVATIONS[activation]['func']
        self.activation_deriv = ACTIVATIONS[activation]['deriv']
        
        np.random.seed(42)
        self.W1 = np.random.randn(input_size, hidden_size) * 0.5
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.5
        self.b2 = np.zeros((1, output_size))
        
        self.loss_history = []
    
    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.activation(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2
    
    def backward(self, X, y, learning_rate=0.1):
        m = X.shape[0]
        
        dz2 = self.a2 - y
        dW2 = (self.a1.T @ dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        da1 = dz2 @ self.W2.T
        dz1 = da1 * self.activation_deriv(self.z1)
        dW1 = (X.T @ dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
    
    def compute_loss(self, y_pred, y_true):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    def train(self, X, y, epochs=1000, learning_rate=0.5):
        for epoch in range(epochs):
            y_pred = self.forward(X)
            loss = self.compute_loss(y_pred, y)
            self.loss_history.append(loss)
            self.backward(X, y, learning_rate)
        return self.loss_history
    
    def predict(self, X):
        return (self.forward(X) > 0.5).astype(int)


def generate_xor_data():
    """生成XOR数据 - 线性不可分问题"""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    return X, y


def generate_circle_data(n_samples=200):
    """生成圆形分类数据 - 非线性可分"""
    np.random.seed(42)
    
    r1 = np.random.uniform(0, 1, n_samples // 2)
    theta1 = np.random.uniform(0, 2 * np.pi, n_samples // 2)
    X1 = np.column_stack([r1 * np.cos(theta1), r1 * np.sin(theta1)])
    y1 = np.zeros((n_samples // 2, 1))
    
    r2 = np.random.uniform(1.5, 2.5, n_samples // 2)
    theta2 = np.random.uniform(0, 2 * np.pi, n_samples // 2)
    X2 = np.column_stack([r2 * np.cos(theta2), r2 * np.sin(theta2)])
    y2 = np.ones((n_samples // 2, 1))
    
    X = np.vstack([X1, X2])
    y = np.vstack([y1, y2])
    
    indices = np.random.permutation(n_samples)
    return X[indices], y[indices]


def train_and_compare(X, y, title, epochs=2000, learning_rate=1.0):
    """训练并对比不同激活函数"""
    results = {}
    
    for act_name in ACTIVATIONS.keys():
        print(f"   训练 {ACTIVATIONS[act_name]['name']}...")
        nn = SimpleNeuralNetwork(
            input_size=X.shape[1],
            hidden_size=8,
            output_size=1,
            activation=act_name
        )
        nn.train(X, y, epochs=epochs, learning_rate=learning_rate)
        y_pred = nn.predict(X)
        accuracy = np.mean(y_pred == y)
        results[act_name] = {
            'model': nn,
            'loss_history': nn.loss_history,
            'accuracy': accuracy
        }
        print(f"      最终准确率: {accuracy * 100:.1f}%")
    
    return results


def visualize_training_comparison(results, title):
    """可视化训练对比"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax = axes[0]
    for act_name, result in results.items():
        ax.plot(result['loss_history'], 
                color=ACTIVATIONS[act_name]['color'],
                linewidth=2,
                label=f"{ACTIVATIONS[act_name]['name']} (acc={result['accuracy']*100:.1f}%)")
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'{title}: Training Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[1]
    act_names = list(results.keys())
    accuracies = [results[name]['accuracy'] * 100 for name in act_names]
    colors = [ACTIVATIONS[name]['color'] for name in act_names]
    labels = [ACTIVATIONS[name]['name'] for name in act_names]
    
    bars = ax.bar(labels, accuracies, color=colors, alpha=0.7)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(f'{title}: Final Accuracy')
    ax.set_ylim(0, 110)
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
    ax.axhline(y=100, color='green', linestyle='--', alpha=0.5, label='Perfect')
    ax.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='Random')
    
    plt.tight_layout()
    plt.savefig(f'training_comparison_{title.lower().replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
    plt.show()


def visualize_decision_boundary(results, X, y, title):
    """可视化决策边界"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.flatten()
    
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    
    for idx, (act_name, result) in enumerate(results.items()):
        ax = axes[idx]
        
        Z = result['model'].forward(grid)
        Z = Z.reshape(xx.shape)
        
        ax.contourf(xx, yy, Z, levels=50, cmap='RdYlBu', alpha=0.6)
        ax.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)
        
        y_flat = y.flatten()
        ax.scatter(X[y_flat == 0, 0], X[y_flat == 0, 1], 
                   c='blue', edgecolors='black', s=50, label='Class 0')
        ax.scatter(X[y_flat == 1, 0], X[y_flat == 1, 1], 
                   c='red', edgecolors='black', s=50, label='Class 1')
        
        ax.set_title(f"{ACTIVATIONS[act_name]['name']}\nAccuracy: {result['accuracy']*100:.1f}%")
        ax.set_xlabel('x1')
        ax.set_ylabel('x2')
        ax.legend(loc='upper right')
    
    plt.suptitle(f'{title}: Decision Boundaries', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(f'decision_boundary_{title.lower().replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
    plt.show()


def main():
    print("=" * 60)
    print("激活函数对比实验")
    print("=" * 60)
    
    print("\n1. 可视化激活函数及其导数...")
    visualize_activation_functions()
    
    print("\n2. XOR问题测试 (经典的非线性可分问题)...")
    X_xor, y_xor = generate_xor_data()
    results_xor = train_and_compare(X_xor, y_xor, "XOR Problem", epochs=5000, learning_rate=2.0)
    visualize_training_comparison(results_xor, "XOR Problem")
    visualize_decision_boundary(results_xor, X_xor, y_xor, "XOR Problem")
    
    print("\n3. 圆形分类问题测试...")
    X_circle, y_circle = generate_circle_data(n_samples=200)
    results_circle = train_and_compare(X_circle, y_circle, "Circle Problem", epochs=3000, learning_rate=1.0)
    visualize_training_comparison(results_circle, "Circle Problem")
    visualize_decision_boundary(results_circle, X_circle, y_circle, "Circle Problem")
    
    print("\n" + "=" * 60)
    print("关键发现:")
    print("=" * 60)
    print("1. 无激活函数 (线性):")
    print("   - 无法解决非线性问题 (如XOR)")
    print("   - 决策边界只能是直线")
    print("\n2. Sigmoid:")
    print("   - 输出范围 (0, 1)，适合概率输出")
    print("   - 存在梯度消失问题 (两端梯度接近0)")
    print("\n3. Tanh:")
    print("   - 输出范围 (-1, 1)，零中心化")
    print("   - 通常比Sigmoid收敛更快")
    print("\n4. ReLU:")
    print("   - 计算简单，训练快")
    print("   - 存在'死亡ReLU'问题 (负数区域梯度为0)")
    print("   - 现代深度学习中最常用")
    print("=" * 60)


if __name__ == "__main__":
    main()
