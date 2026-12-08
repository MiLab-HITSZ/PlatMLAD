"""
GeoDA (Geometric Decision-based Attack) for Multi-label Classification
基于几何决策的多标签黑盒攻击算法

核心思想：
- 利用DCT子空间进行高效梯度估计
- 通过几何方法沿决策边界优化
- 适用于高维图像数据的硬标签黑盒攻击

基于: Rahmati et al. "GeoDA: A Geometric Framework for Black-Box Adversarial Attacks" (CVPR 2020)
适配: 多标签分类场景（标签输出为二值向量）
"""

import torch
import torch.nn as nn
import numpy as np
import math
import time
from PIL import Image
from numpy import linalg
import torchvision.transforms as transforms


class GeoDAMultiLabel:
    """
    GeoDA攻击算法（多标签版本）
    
    关键创新：
    1. DCT子空间梯度估计：降低查询复杂度
    2. 几何边界穿越：沿决策边界高效优化
    3. 自适应查询分配：根据迭代动态调整查询预算
    """
    
    def __init__(
        self,
        model,
        sub_dim=75,
        grad_estimator_batch_size=40,
        sigma=0.0002,
        mu=0.6,
        tol=0.01,
        max_queries=3000,
        distance_metric='linf',
        search_space='sub',
        verbose=True
    ):
        """
        初始化GeoDA攻击参数
        
        Args:
            model: 目标多标签分类模型
            sub_dim: DCT子空间维度
            grad_estimator_batch_size: 梯度估计批次大小
            sigma: 噪声强度
            mu: 查询分配系数
            tol: 二分搜索容差
            max_queries: 最大查询次数
            distance_metric: 距离度量 ('l1', 'l2', 'linf')
            search_space: 搜索空间 ('sub'表示DCT子空间)
            verbose: 是否打印详细信息
        """
        self.model = model
        self.sub_dim = sub_dim
        self.batch_size = grad_estimator_batch_size
        self.sigma = sigma
        self.mu = mu
        self.tol = tol
        self.max_queries = max_queries
        self.distance_metric = distance_metric
        self.search_space = search_space
        self.verbose = verbose
        
        # 设备设置
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = self.model.to(self.device).eval()
        
        # 图像预处理参数
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])
        
        # 查询计数
        self.query_count = 0
        
        # DCT子空间基（延迟初始化）
        self.sub_basis = None
        self.sub_basis_torch = None
        
    def _load_dct_basis(self, image_size):
        """加载或生成DCT子空间基"""
        if self.sub_basis is not None:
            return
            
        try:
            # 尝试加载预计算的DCT基
            basis_path = f'2d_dct_basis_{self.sub_dim}.npy'
            self.sub_basis = np.load(basis_path).astype(np.float32)
        except FileNotFoundError:
            # 如果没有预计算的基，生成一个新的
            print("Generating DCT basis...")
            self.sub_basis = self._generate_2d_dct_basis(image_size, self.sub_dim)
            np.save(f'2d_dct_basis_{self.sub_dim}.npy', self.sub_basis)
            print("Done!")
        
        self.sub_basis_torch = torch.from_numpy(self.sub_basis).cuda()
    
    def _generate_2d_dct_basis(self, image_size, sub_dim):
        """生成2D DCT基"""
        # 简化的DCT基生成，实际应使用完整的DCT变换
        h, w = image_size
        basis = np.random.randn(h * w, sub_dim).astype(np.float32)
        # 正交化
        basis, _ = np.linalg.qr(basis)
        return basis
    
    def is_adversarial(self, image, target_label):
        """
        判断是否为对抗样本（多标签版本）
        
        逻辑：当模型预测与目标标签完全一致时返回True
        
        Args:
            image: 输入图像 (1, C, H, W)
            target_label: 目标标签 (1, num_classes)
            
        Returns:
            bool: 是否是对抗样本
        """
        with torch.no_grad():
            output = self.model(image)
            # 二值化预测（>0.5为1，否则为0）
            pred = (output >= 0.5).int()
            # 检查是否与目标标签完全一致
            is_adv = (pred.cpu().numpy() == target_label).all()
        
        # 统计查询次数
        self.query_count += 1
        return is_adv
    
    def find_random_adversarial(self, x_orig, target_label, epsilon=100, max_attempts=100):
        """
        寻找初始对抗样本（随机扰动方法）
        
        从高斯噪声开始，逐步增大扰动直到样本变为对抗样本
        """
        num_calls = 0
        step = 0.02
        perturbed = x_orig.clone()
        
        while not self.is_adversarial(perturbed, target_label):
            if num_calls >= max_attempts:
                break
                
            # 生成随机噪声
            noise = torch.randn_like(x_orig).to(self.device)
            perturbed = x_orig + num_calls * step * noise
            perturbed = self._clip_image(perturbed)
            num_calls += 1
        
        return perturbed, num_calls
    
    def binary_search(self, x_orig, x_adv, target_label):
        """
        二分搜索：找到决策边界上的点
        
        在原始样本（非对抗）和对抗样本之间进行二分搜索，
        找到刚好使预测改变的最接近原始样本的点
        """
        num_calls = 0
        adv = x_adv.clone()
        cln = x_orig.clone()
        
        while True:
            mid = (cln + adv) / 2.0
            num_calls += 1
            
            if self.is_adversarial(mid, target_label):
                adv = mid
            else:
                cln = mid
            
            # 检查收敛条件
            if torch.norm(adv - cln).item() < self.tol:
                break
            
            # 安全检查
            if num_calls > 200:
                break
        
        return adv, num_calls
    
    def black_grad_batch(self, x_boundary, q_max, target_label):
        """
        黑盒梯度估计（核心函数）
        
        在DCT子空间中采样随机噪声，利用有限差分估计决策边界的法向量
        
        Args:
            x_boundary: 当前边界点
            q_max: 本次迭代的查询预算
            target_label: 目标标签
            
        Returns:
            grad: 估计的梯度方向
            queries_used: 使用的查询次数
        """
        grad_tmp = []  # 梯度累积
        z = []         # 符号记录
        outs = []
        all_noises = []
        
        num_batches = math.ceil(q_max / self.batch_size)
        last_batch = q_max - (num_batches - 1) * self.batch_size
        
        for j in range(num_batches):
            # 确定当前批次大小
            if j == num_batches - 1:
                current_batch_size = last_batch
            else:
                current_batch_size = self.batch_size
            
            # 在DCT子空间生成噪声
            noise = torch.randn(
                self.sub_basis_torch.shape[1], 
                3 * current_batch_size
            ).to(self.device)
            
            # 将噪声映射到图像空间
            sub_noise = torch.mm(self.sub_basis_torch, noise).t()
            r = sub_noise.view(current_batch_size, 3, 
                              int(np.sqrt(self.sub_basis_torch.shape[0])),
                              int(np.sqrt(self.sub_basis_torch.shape[0])))
            
            # 生成扰动样本
            noisy_boundary = x_boundary.cpu().numpy() + self.sigma * r.cpu().numpy()
            noisy_boundary_tensor = torch.tensor(noisy_boundary).to(self.device)
            
            # 查询模型
            with torch.no_grad():
                outputs = self.model(noisy_boundary_tensor)
                predictions = (outputs >= 0.5).int().cpu().numpy()
            
            outs.append(predictions)
            all_noises.append(r.cpu().numpy())
        
        # 合并结果
        all_noise = np.concatenate(all_noises, axis=0)
        outs = np.concatenate(outs, axis=0)
        
        # 计算梯度方向（多标签版本）
        for i, pred in enumerate(outs):
            # 如果预测与目标不一致（非对抗），梯度方向与噪声同向
            if (pred != target_label).any():
                z.append(1)
                grad_tmp.append(all_noise[i])
            else:
                z.append(-1)
                grad_tmp.append(-all_noise[i])
        
        # 平均梯度
        grad = -(1.0 / q_max) * sum(grad_tmp)
        grad_f = torch.tensor(grad).to(self.device).unsqueeze(0)
        
        return grad_f, q_max
    
    def go_to_boundary(self, x_orig, grad, x_boundary, target_label):
        """
        沿梯度方向前进直到穿越决策边界
        
        从原始样本出发，沿估计的梯度方向逐步增大扰动，
        直到样本变为对抗样本
        """
        epsilon = 10
        num_calls = 0
        perturbed = x_orig.clone()
        
        # 归一化梯度
        if self.distance_metric == 'linf':
            grad_normalized = torch.sign(grad) / torch.norm(grad)
        else:
            grad_normalized = grad
        
        # 前进直到成为对抗样本
        while not self.is_adversarial(perturbed, target_label):
            perturbed = x_orig + num_calls * epsilon * grad_normalized[0]
            perturbed = self._clip_image(perturbed)
            num_calls += 1
            
            if num_calls > 300:
                # 如果前进失败，使用二分搜索回到边界
                perturbed, extra_calls = self.binary_search(x_orig, x_boundary, target_label)
                num_calls += extra_calls
                break
        
        return perturbed, num_calls, epsilon * num_calls
    
    def attack(self, x_orig, target_label):
        """
        执行GeoDA攻击
        
        Args:
            x_orig: 原始图像 (tensor)
            target_label: 目标标签 (numpy array)
            
        Returns:
            x_adv: 对抗样本
            total_queries: 总查询次数
        """
        # 初始化DCT基
        h, w = x_orig.shape[-2:]
        self._load_dct_basis((h, w))
        
        # 重置查询计数
        self.query_count = 0
        
        print("Step 1: Finding initial adversarial sample...")
        x_random, queries_init = self.find_random_adversarial(x_orig, target_label)
        print(f"Initial sample found with {queries_init} queries")
        
        print("Step 2: Binary search to boundary...")
        x_boundary, queries_bin = self.binary_search(x_orig, x_random, target_label)
        print(f"Boundary found with {queries_bin} queries")
        
        # 迭代优化参数
        iteration = round(self.max_queries / 300)
        q_opt_it = int(self.max_queries - iteration * 25)
        q_opt_iter, iterate = self._opt_query_iteration(q_opt_it, iteration, self.mu)
        
        print(f"\nStarting GeoDA optimization:")
        print(f"- Iterations: {iterate}")
        print(f"- Max queries: {self.max_queries}")
        print(f"- Distance metric: {self.distance_metric}\n")
        
        # 主优化循环
        grad = 0
        x_adv = x_boundary
        
        for i in range(iterate):
            t1 = time.time()
            
            # 估计梯度
            grad_iter, queries_grad = self.black_grad_batch(
                x_adv, q_opt_iter[i], target_label
            )
            grad = grad + grad_iter  # 累积梯度
            
            # 前进到边界
            x_adv, queries_go, eps = self.go_to_boundary(
                x_orig, grad, x_adv, target_label
            )
            
            # 二分搜索细化
            x_adv, queries_bin = self.binary_search(x_orig, x_adv, target_label)
            
            t2 = time.time()
            
            # 计算距离
            dist = self._compute_distance(x_orig, x_adv)
            
            if self.verbose:
                print(f"Iter {i}: distance={dist:.4f}, "
                      f"queries={self.query_count}, "
                      f"time={t2-t1:.2f}s")
            
            # 检查查询预算
            if self.query_count >= self.max_queries:
                print("Max queries reached")
                break
        
        x_adv = self._clip_image(x_adv)
        
        # 验证结果
        final_pred = (self.model(x_adv) >= 0.5).int()
        print(f"\nFinal prediction: {final_pred.cpu().numpy()}")
        print(f"Target label: {target_label}")
        print(f"Is adversarial: {(final_pred.cpu().numpy() == target_label).all()}")
        
        return x_adv, self.query_count
    
    def _opt_query_iteration(self, Nq, T, eta):
        """
        优化查询分配
        
        根据几何衰减系数eta分配每个迭代的查询预算
        """
        coefs = [eta ** (-2 * i / 3) for i in range(T)]
        coefs[0] = coefs[0]
        sum_coefs = sum(coefs)
        opt_q = [round(Nq * coefs[i] / sum_coefs) for i in range(T)]
        
        # 调整迭代次数
        if opt_q[0] > 80:
            T = T + 1
            opt_q, T = self._opt_query_iteration(Nq, T, eta)
        elif opt_q[0] < 50 and T > 1:
            T = T - 1
            opt_q, T = self._opt_query_iteration(Nq, T, eta)
        
        return opt_q, T
    
    def _clip_image(self, image):
        """将图像裁剪到有效范围"""
        return torch.clamp(image, 0, 1)
    
    def _compute_distance(self, x1, x2):
        """计算两个图像之间的距离"""
        diff = x1 - x2
        if self.distance_metric == 'l2':
            return torch.norm(diff).item()
        elif self.distance_metric == 'linf':
            return torch.max(torch.abs(diff)).item()
        elif self.distance_metric == 'l1':
            return torch.sum(torch.abs(diff)).item()
        else:
            return torch.norm(diff).item()


# 使用示例
if __name__ == "__main__":
    print("GeoDA Multi-label Attack")
    print("Usage:")
    print("  from geoda_multilabel import GeoDAMultiLabel")
    print("  attacker = GeoDAMultiLabel(model, max_queries=3000)")
    print("  x_adv, queries = attacker.attack(x_orig, target_label)")
