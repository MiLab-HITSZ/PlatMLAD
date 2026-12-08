"""
SurFree Attack for Multi-label Classification
基于几何方法的硬标签黑盒攻击（多标签版本）

核心思想：
- 利用决策边界的几何特性，避免昂贵的梯度估计
- 在极坐标系中构造超平面，通过旋转角度搜索更优方向
- 使用DCT基生成正交方向向量

基于: Groliere et al. "SurFree: a Fast Surrogate-free Black-box Attack"
适配: 多标签分类场景（标签输出为二值向量）
"""

import math
import random
import numpy as np
import torch
import os

# 导入工具函数（根据你的项目结构调整）
# from utils.attack import _get_init_with_noise
# from utils.utils import atleast_kdim
# import utils.dct as torch_dct


def atleast_kdim(x, k):
    """将张量扩展至至少k维"""
    while x.ndim < k:
        x = x.unsqueeze(-1)
    return x


def distance(a, b):
    """计算批次图像的距离"""
    return (a - b).flatten(1).norm(dim=1)


class SurFreeMultiLabel:
    """
    SurFree攻击算法（多标签版本）
    
    特点：
    1. 几何方法：无需梯度估计，利用决策边界几何特性
    2. 极坐标搜索：在圆形路径上寻找更优对抗样本
    3. DCT基：使用离散余弦变换生成方向向量
    4. 正交化：Gram-Schmidt保持方向多样性
    """
    
    def __init__(
        self,
        steps: int = 100,
        max_queries: int = 300,
        BS_gamma: float = 0.01,
        BS_max_iteration: int = 10,
        theta_max: float = 30.0,
        n_ortho: int = 100,
        rho: float = 0.98,
        T: int = 1,
        with_alpha_line_search: bool = True,
        with_distance_line_search: bool = False,
        with_interpolation: bool = False,
        final_line_search: bool = True,
        quantification: bool = True,
        clip: bool = True
    ):
        """
        初始化SurFree攻击参数
        
        Args:
            steps: 迭代步数
            max_queries: 最大查询次数
            BS_gamma: 二分搜索精度阈值
            BS_max_iteration: 二分搜索最大迭代次数
            theta_max: 最大搜索角度（度）
            n_ortho: 保持正交的历史方向数
            rho: 角度调整因子（0<rho<1）
            T: 角度评估的采样点数
            with_alpha_line_search: 是否对角度进行二分搜索
            with_distance_line_search: 是否进行距离二分搜索
            with_interpolation: 是否使用插值优化
            final_line_search: 最后是否进行二分搜索细化
            quantification: 是否量化到255色阶
            clip: 是否裁剪到[0,1]
        """
        self._steps = steps
        self._max_queries = max_queries
        self._BS_gamma = BS_gamma
        self._BS_max_iteration = BS_max_iteration
        self._theta_max = theta_max
        self.n_ortho = n_ortho
        self.rho = rho
        self.T = T
        self.with_alpha_line_search = with_alpha_line_search
        self.with_distance_line_search = with_distance_line_search
        self.with_interpolation = with_interpolation
        self.final_line_search = final_line_search
        self.quantification = quantification
        self.clip = clip
        
        assert 0 < self.rho <= 1, "rho must be in (0, 1]"
        
        # 运行时数据
        self._directions_ortho = {}
        self._nqueries = None
        self._images_finished = None
        self.best_advs = None
        self.X = None
        self._model = None
        self.tar = None
        
    def _quantify(self, x):
        """量化到255色阶再归一化，模拟真实图像存储"""
        return (x * 255).round() / 255
    
    def __call__(self, model, X, labels, target_labels, starting_points=None, **kwargs):
        """
        执行SurFree攻击
        
        Args:
            model: 目标多标签模型
            X: 原始图像批次，形状(N, C, H, W)
            labels: 原始标签（未使用，仅兼容接口）
            target_labels: 目标标签（无目标攻击时为全零）
            starting_points: 初始对抗样本（可选）
            **kwargs: 包含basis_params基函数参数
            
        Returns:
            best_advs: 生成的对抗样本
        """
        self._nqueries = torch.zeros(len(X)).to(X.device)
        self._model = model
        self.X = X
        self.tar = target_labels
        self.theta_max = torch.ones(len(X)).to(X.device) * self._theta_max
        
        # 步骤1: 获取初始对抗样本（使用噪声初始化或提供的起点）
        if starting_points is None:
            # 通过随机噪声混合找到初始对抗样本
            self.best_advs = self._get_init_with_noise(model, X, target_labels)
        else:
            self.best_advs = starting_points
        
        # 检查原始样本是否已经是 adversarial
        is_adv = self._check_already_adversarial(X, target_labels)
        self._images_finished = is_adv.cuda()
        
        # 如果原始样本已是对抗样本，则以其为起点
        self.best_advs = torch.where(
            atleast_kdim(self._images_finished, len(X.shape)), 
            X, 
            self.best_advs
        )
        
        # 二分搜索投影到决策边界
        self.best_advs = self._binary_search(self.best_advs, boost=True)
        
        # 初始化正交方向（从当前best_advs指向X的方向）
        fd = self.best_advs - self.X
        self._directions_ortho = {
            i: v.unsqueeze(0) / v.norm() 
            for i, v in enumerate(fd)
        }
        
        # 加载DCT基
        basis_params = kwargs.get("basis_params", {})
        self._basis = Basis(self.X, **basis_params)
        
        # 主循环：迭代优化
        for step_i in range(self._steps):
            print(f"Step: {step_i}")
            
            # 获取候选对抗样本
            candidates = self._get_candidates()
            candidates = candidates.transpose(1, 0)  # (batch, n_candidates, ...)
            
            # 选择距离原始样本最远的候选
            best_candidates = torch.zeros_like(self.best_advs)
            for i, x_orig in enumerate(self.X):
                x_repeated = x_orig.unsqueeze(0).repeat(len(candidates[i]), 1, 1, 1)
                idx = distance(x_repeated, candidates[i]).argmax()
                best_candidates[i] = candidates[i][idx]
            
            # 更新最优对抗样本
            is_success = distance(best_candidates, self.X) < distance(self.best_advs, self.X)
            self.best_advs = torch.where(
                atleast_kdim(is_success * self._images_finished.logical_not(), 
                           len(best_candidates.shape)), 
                best_candidates, 
                self.best_advs
            )
            
            print("Best distance:", distance(X, self.best_advs).cpu().numpy())
            
            if self._images_finished.all():
                print("Max queries attained for all images.")
                break
        
        # 最终二分搜索细化
        if self.final_line_search:
            self.best_advs = self._binary_search(self.best_advs, boost=True)
        
        if self.quantification:
            self.best_advs = self._quantify(self.best_advs)
        
        return self.best_advs
    
    def _check_already_adversarial(self, X, target_labels):
        """检查原始样本是否已经是目标对抗样本"""
        with torch.no_grad():
            output = self._model(X)
            pred = torch.where((output - 0.5) > 0, 1, 0)
            is_adv = torch.sum((pred != target_labels.cuda()), dim=1) == 0
        return is_adv
    
    def _is_adversarial(self, perturbed):
        """
        判断是否为对抗样本（多标签版本）
        
        逻辑：当模型预测与目标标签完全一致时返回True
        """
        if self.quantification:
            perturbed = self._quantify(perturbed)
        
        with torch.no_grad():
            output = self._model(perturbed)
            pred = torch.where((output - 0.5) > 0, 1, 0)
            is_adv = torch.sum((pred != self.tar.cuda()), dim=1) == 0
        
        # 统计查询次数
        for i, p in enumerate(perturbed):
            if not (p == 0).all() and not self._images_finished[i]:
                self._nqueries[i] += 1
        
        self._images_finished = self._nqueries > self._max_queries
        return is_adv.cuda()
    
    def _get_candidates(self):
        """
        生成候选对抗样本
        
        核心逻辑：
        1. 使用DCT基生成与历史方向正交的新方向
        2. 在圆形路径上搜索最优角度
        3. 可选：二分搜索细化角度和距离
        """
        epsilon = torch.zeros(len(self.X)).to(self.X.device)
        direction_2 = torch.zeros_like(self.X)
        distances = (self.X - self.best_advs).flatten(1).norm(dim=1)
        
        iteration = 0
        max_iterations = 50  # 防止无限循环
        
        # 循环直到找到有效角度或达到最大迭代
        while (epsilon == 0).any() and iteration < max_iterations:
            iteration += 1
            epsilon = torch.where(self._images_finished, 
                                torch.ones_like(epsilon), epsilon)
            
            # 为未完成样本生成新的正交方向
            indexes = [i for i, eps in enumerate(epsilon) if eps == 0]
            new_directions = self._basis.get_vector(
                self._directions_ortho, 
                indexes=indexes
            )
            
            direction_2 = torch.where(
                atleast_kdim(epsilon == 0, len(direction_2.shape)),
                new_directions,
                direction_2
            )
            
            # 更新历史方向（保持正交性）
            for i, eps_i in enumerate(epsilon):
                if eps_i == 0:
                    if i not in self._directions_ortho:
                        self._directions_ortho[i] = direction_2[i].unsqueeze(0)
                    else:
                        # 保留第一个方向，移除旧的，添加新方向
                        self._directions_ortho[i] = torch.cat((
                            self._directions_ortho[i][:1],
                            self._directions_ortho[i][1 - self.n_ortho:], 
                            direction_2[i].unsqueeze(0)
                        ), dim=0)
            
            # 获取演化函数（极坐标圆形路径）
            function_evolution = self._get_evolution_function(direction_2)
            
            # 搜索最优角度
            new_epsilons = self._get_best_theta(function_evolution, epsilon == 0)
            
            # 更新角度和调整因子
            self.theta_max = torch.where(
                new_epsilons == 0, 
                self.theta_max * self.rho,  # 未找到则缩小角度范围
                self.theta_max
            )
            self.theta_max = torch.where(
                (new_epsilons != 0) * (epsilon == 0), 
                self.theta_max / self.rho,  # 找到则扩大角度范围
                self.theta_max
            )
            epsilon = torch.where(
                (new_epsilons != 0) * (epsilon == 0), 
                new_epsilons, 
                epsilon
            )
        
        # 角度二分搜索细化
        function_evolution = self._get_evolution_function(direction_2)
        if self.with_alpha_line_search:
            epsilon = self._alpha_binary_search(function_evolution, epsilon)
        
        epsilon = epsilon.unsqueeze(0)
        if self.with_interpolation:
            epsilon = torch.cat((epsilon, epsilon / 2), dim=0)
        
        # 生成候选样本
        candidates = torch.cat([
            function_evolution(eps).unsqueeze(0) 
            for eps in epsilon
        ], dim=0)
        
        # 插值优化（可选）
        if self.with_interpolation:
            candidates = self._interpolate_candidates(candidates, function_evolution)
        
        # 距离二分搜索（可选）
        if self.with_distance_line_search:
            for i, candidate in enumerate(candidates):
                candidates[i] = self._binary_search(candidate, boost=True)
        
        return candidates
    
    def _get_evolution_function(self, direction_2):
        """
        获取圆形演化函数
        
        在极坐标中，从X出发，沿direction_1（指向当前best_advs）
        和direction_2（正交方向）构造圆形路径
        """
        distances = (self.best_advs - self.X).flatten(1).norm(dim=1, keepdim=True)
        direction_1 = (self.best_advs - self.X).flatten(1) / distances
        direction_1 = direction_1.reshape(self.X.shape)
        
        if self.clip:
            return lambda theta: (
                self.X + self._circular_step(direction_1, direction_2, distances, theta)
            ).clip(0, 1)
        else:
            return lambda theta: (
                self.X + self._circular_step(direction_1, direction_2, distances, theta)
            )
    
    def _circular_step(self, dir1, dir2, r, degree):
        """
        在圆形路径上走一步
        
        公式: r * cos(θ) * [cos(θ) * dir1 + sin(θ) * dir2]
        其中dir1指向当前best_advs，dir2是正交方向
        """
        degree = atleast_kdim(degree, len(dir1.shape))
        r = atleast_kdim(r, len(dir1.shape))
        
        # 极坐标到笛卡尔坐标
        results = (torch.cos(degree * np.pi/180) * dir1 + 
                  torch.sin(degree * np.pi/180) * dir2)
        # 缩放因子
        results = results * r * torch.cos(degree * np.pi / 180)
        return results
    
    def _get_best_theta(self, function_evolution, mask):
        """
        搜索最优角度
        
        在[-T*theta_max, T*theta_max]范围内采样，寻找使样本保持
        对抗性且角度最大的方向
        """
        coefficients = torch.zeros(2 * self.T).to(self.X.device)
        for i in range(self.T):
            coefficients[2 * i] = 1 - (i / self.T)
            coefficients[2 * i + 1] = -coefficients[2 * i]
        
        best_params = torch.zeros_like(self.theta_max)
        
        for coeff in coefficients:
            params = coeff * self.theta_max
            x_evol = function_evolution(params)
            
            # 只评估未找到方向的样本
            x = torch.where(
                atleast_kdim((best_params == 0) * mask, len(self.X.shape)), 
                x_evol, 
                torch.zeros_like(self.X)
            )
            
            is_advs = self._is_adversarial(x)
            best_params = torch.where(
                (best_params == 0) * mask * is_advs,
                params,
                best_params
            )
            
            if (best_params != 0).all():
                break
        
        return best_params
    
    def _alpha_binary_search(self, function_evolution, lower):
        """对角度进行二分搜索细化"""
        mask = self._images_finished.logical_not()
        
        def get_alpha(theta):
            return 1 - torch.cos(theta * np.pi / 180)
        
        lower = torch.where(mask, lower, torch.zeros_like(lower))
        check_opposite = lower > 0
        
        # 确定上界
        upper = torch.where(
            torch.logical_and(abs(lower) != self.theta_max, mask), 
            lower + torch.sign(lower) * self.theta_max / self.T,
            torch.zeros_like(lower)
        )
        
        mask_upper = torch.logical_and(upper == 0, mask)
        max_angle = torch.ones_like(lower) * 180
        
        iteration = 0
        max_iter = 20
        
        # 寻找有效的上下界
        while mask_upper.any() and iteration < max_iter:
            iteration += 1
            new_upper = lower + torch.sign(lower) * self.theta_max / self.T
            new_upper = torch.where(new_upper < max_angle, new_upper, max_angle)
            new_upper_x = function_evolution(new_upper)
            
            x = torch.where(
                atleast_kdim(mask_upper, len(self.X.shape)),
                new_upper_x,
                torch.zeros_like(self.X)
            )
            
            is_advs = self._is_adversarial(x)
            lower = torch.where(
                torch.logical_and(mask_upper, is_advs), 
                new_upper, 
                lower
            )
            upper = torch.where(
                torch.logical_and(mask_upper, is_advs.logical_not()), 
                new_upper, 
                upper
            )
            mask_upper = mask_upper * is_advs * self._images_finished.logical_not()
        
        lower = torch.where(self._images_finished, torch.zeros_like(lower), lower)
        upper = torch.where(self._images_finished, torch.zeros_like(upper), upper)
        
        # 二分搜索
        step = 0
        over_gamma = abs(get_alpha(upper) - get_alpha(lower)) > self._BS_gamma
        
        while (step < self._BS_max_iteration and over_gamma.any()):
            mid_bound = (upper + lower) / 2
            mid = torch.where(
                atleast_kdim(torch.logical_and(mid_bound != 0, over_gamma), 
                           len(self.X.shape)),
                function_evolution(mid_bound),
                torch.zeros_like(self.X)
            )
            is_adv = self._is_adversarial(mid)
            
            # 检查相反方向
            mid_opp = torch.where(
                atleast_kdim(torch.logical_and(check_opposite, over_gamma), 
                           len(mid.shape)),
                function_evolution(-mid_bound),
                torch.zeros_like(mid)
            )
            is_adv_opp = self._is_adversarial(mid_opp)
            
            # 更新边界
            lower = torch.where(mask * over_gamma * is_adv, mid_bound, lower)
            lower = torch.where(
                mask * over_gamma * is_adv.logical_not() * check_opposite * is_adv_opp, 
                -mid_bound, 
                lower
            )
            upper = torch.where(
                mask * over_gamma * is_adv.logical_not() * check_opposite * is_adv_opp, 
                -upper, 
                upper
            )
            upper = torch.where(
                mask * over_gamma * (abs(lower) != abs(mid_bound)), 
                mid_bound, 
                upper
            )
            
            check_opposite = (mask * over_gamma * check_opposite * 
                            is_adv_opp * (lower > 0))
            over_gamma = abs(get_alpha(upper) - get_alpha(lower)) > self._BS_gamma
            step += 1
        
        return lower
    
    def _binary_search(self, perturbed, boost=False):
        """
        二分搜索：将对抗样本投影到决策边界
        
        在原始样本和对抗样本之间进行二分搜索，
        找到刚好使预测改变的边界点
        """
        highs = torch.ones(len(perturbed)).to(perturbed.device)
        d = np.prod(perturbed.shape[1:])
        thresholds = self._BS_gamma / (d * math.sqrt(d))
        lows = torch.zeros_like(highs)
        mask = atleast_kdim(self._images_finished, len(perturbed.shape))
        
        # Boost：先尝试靠近原始样本的方向
        if boost:
            boost_vec = torch.where(
                mask, 
                torch.zeros_like(perturbed), 
                0.2 * self.X + 0.8 * perturbed
            )
            is_advs = self._is_adversarial(boost_vec)
            is_advs = atleast_kdim(is_advs, len(self.X.shape))
            originals = torch.where(is_advs.logical_not(), boost_vec, self.X)
            perturbed = torch.where(is_advs, boost_vec, perturbed)
        else:
            originals = self.X
        
        iteration = 0
        while (torch.any(highs - lows > thresholds) and 
               iteration < self._BS_max_iteration):
            iteration += 1
            mids = (lows + highs) / 2
            epsilon = atleast_kdim(mids, len(originals.shape))
            
            mids_perturbed = torch.where(
                mask, 
                torch.zeros_like(perturbed), 
                (1.0 - epsilon) * originals + epsilon * perturbed
            )
            
            is_adversarial_ = self._is_adversarial(mids_perturbed)
            highs = torch.where(is_adversarial_, mids, highs)
            lows = torch.where(is_adversarial_, lows, mids)
        
        epsilon = atleast_kdim(highs, len(originals.shape))
        return torch.where(
            mask, 
            perturbed, 
            (1.0 - epsilon) * originals + epsilon * perturbed
        )
    
    def _interpolate_candidates(self, candidates, function_evolution):
        """插值优化：基于几何关系计算更优角度"""
        d = (self.best_advs - self.X).flatten(1).norm(dim=1)
        delta = (self._binary_search(candidates[1], boost=True) - self.X).flatten(1).norm(dim=1)
        theta_star = candidates[0]
        
        # 插值公式
        num = theta_star * (4 * delta - d * (torch.cos(theta_star * np.pi/180) + 3))
        den = 4 * (2 * delta - d * (torch.cos(theta_star * np.pi/180) + 1))
        theta_hat = num / den
        
        q_interp = function_evolution(theta_hat)
        return torch.cat((candidates, q_interp.unsqueeze(0)), dim=0)
    
    def _get_init_with_noise(self, model, X, target_labels):
        """
        使用噪声初始化找到初始对抗样本
        
        通过混合原始图像和随机噪声，二分搜索找到
        刚好使预测改变的最小混合比例
        """
        init_adv = torch.zeros_like(X)
        for i, x in enumerate(X):
            # 找到能改变预测的随机噪声
            found = False
            for _ in range(200):  # 最多尝试200次
                noise = torch.rand_like(x)
                blended = 0.2 * x + 0.8 * noise
                
                with torch.no_grad():
                    pred = torch.where((model(blended.unsqueeze(0)) - 0.5) > 0, 1, 0)
                    if torch.sum((pred != target_labels[i].cuda()), dim=1) == 0:
                        found = True
                        break
            
            if not found:
                init_adv[i] = x  # 如果找不到，使用原始样本
                continue
            
            # 二分搜索找到边界
            low, high = 0.0, 1.0
            best_adv = blended
            for _ in range(10):
                mid = (low + high) / 2
                test = (1 - mid) * x + mid * noise
                with torch.no_grad():
                    pred = torch.where((model(test.unsqueeze(0)) - 0.5) > 0, 1, 0)
                    if torch.sum((pred != target_labels[i].cuda()), dim=1) == 0:
                        high = mid
                        best_adv = test
                    else:
                        low = mid
            
            init_adv[i] = best_adv
        
        return init_adv


class Basis:
    """
    基函数生成器
    
    支持：
    - random: 随机高斯/均匀噪声
    - dct: 离散余弦变换基（利用图像频域特性）
    """
    
    def __init__(self, originals, random_noise="normal", basis_type="dct", **kwargs):
        """
        Args:
            originals: 原始图像批次
            random_noise: "normal"或"uniform"
            basis_type: "random"或"dct"
            **kwargs: DCT参数（beta, frequence_range, dct_type, function, tanh_gamma）
        """
        self.X = originals
        self.basis_type = basis_type
        self.random_noise = random_noise
        self._function_generation = getattr(self, f"_get_vector_{basis_type}")
        
        if basis_type == "dct":
            self._load_dct_params(**kwargs)
        
        assert random_noise in ["normal", "uniform"]
    
    def get_vector(self, ortho_with=None, indexes=None):
        """
        生成与给定方向正交的新方向向量
        
        使用Gram-Schmidt正交化保持方向多样性
        """
        random.seed()
        if indexes is None:
            indexes = range(len(self.X))
        if ortho_with is None:
            ortho_with = {i: None for i in indexes}
        
        r = self._function_generation(indexes)
        vectors = [
            self._gram_schmidt(r[i], ortho_with[i]) 
            if ortho_with[i] is not None else r[i]
            for i in range(len(self.X))
        ]
        vectors = torch.cat([v.unsqueeze(0) for v in vectors], dim=0)
        norms = vectors.flatten(1).norm(dim=1)
        vectors /= atleast_kdim(norms, len(vectors.shape))
        return vectors
    
    def _gram_schmidt(self, v, ortho_with):
        """Gram-Schmidt正交化"""
        v_repeated = v.unsqueeze(0).repeat(len(ortho_with), 1, 1, 1)
        gs_coeff = (ortho_with * v_repeated).flatten(1).sum(1)
        proj = atleast_kdim(gs_coeff, len(ortho_with.shape)) * ortho_with
        v = v - proj.sum(0)
        return v
    
    def _get_vector_random(self, indexes):
        """生成随机方向向量"""
        r = torch.zeros_like(self.X)
        if self.random_noise == "normal":
            r.normal_(0, 1)
        else:
            r.uniform_(0, 1)
        new_v = torch.zeros_like(self.X)
        new_v[indexes] = r[indexes]
        return new_v
    
    def _get_vector_dct(self, indexes):
        """基于DCT生成方向向量（利用图像频域稀疏性）"""
        probs = self.X[indexes].uniform_(0, 3).long() - 1
        r_np = self.dcts[indexes] * probs
        r_np = self._inverse_dct(r_np)
        new_v = torch.zeros_like(self.X)
        new_v[indexes] = r_np + self.X[indexes].normal_(std=self._beta)
        return new_v
    
    def _load_dct_params(self, beta=1e-3, frequence_range=(0, 0.5), 
                         dct_type="full", function="tanh", tanh_gamma=1):
        """加载DCT参数"""
        self._beta = beta
        
        if dct_type == "full":
            self.dcts = self._generate_dct_basis(frequence_range, function, tanh_gamma)
            self._inverse_dct = lambda x: torch.fft.ifft2(torch.complex(x, torch.zeros_like(x))).real
        else:
            raise NotImplementedError("Only full DCT is implemented")
    
    def _generate_dct_basis(self, freq_range, func, gamma):
        """生成DCT基"""
        # 简化的DCT基生成，实际应使用torch_dct库
        dcts = torch.zeros_like(self.X)
        # 这里应实现完整的DCT基生成逻辑
        return dcts


if __name__ == "__main__":
    print("SurFree Multi-label Attack Implementation")
    print("Usage: from surfree_multilabel import SurFreeMultiLabel")
    print("\nKey features:")
    print("- Geometric method (no gradient estimation)")
    print("- Circular evolution in polar coordinates")
    print("- DCT basis for direction generation")
    print("- Gram-Schmidt orthogonalization")
