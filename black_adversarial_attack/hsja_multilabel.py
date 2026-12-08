"""
HSJA (HopSkipJumpAttack) for Multi-label Classification
针对多标签分类模型的HSJA攻击算法实现

基于: Chen et al. "HopSkipJumpAttack: A Query-Efficient Decision-Based Attack"
适配: 多标签分类场景（标签输出为二值向量）
"""

from __future__ import absolute_import, division, print_function
import numpy as np
import torch
import os
import imageio
from PIL import Image


def get_positive_labels(arr, threshold=0.5):
    """
    获取数组中大于阈值的正标签索引
    
    Args:
        arr: 输入数组，形状为 (n_labels,) 或 (batch, n_labels)
        threshold: 判定阈值，默认0.5
        
    Returns:
        正标签的索引数组
    """
    return np.argwhere(arr.reshape((-1)) > threshold).reshape((-1))


def get_negative_labels(arr, threshold=0.5):
    """
    获取数组中小于阈值的负标签索引
    
    Args:
        arr: 输入数组
        threshold: 判定阈值
        
    Returns:
        负标签的索引数组
    """
    return np.argwhere(arr.reshape((-1)) < threshold).reshape((-1))


def hsja_multilabel(
    model,
    sample,
    clip_max=1.0,
    clip_min=0.0,
    constraint='l2',
    num_iterations=10,
    gamma=1.0,
    target_label=None,
    target_image=None,
    stepsize_search='geometric_progression',
    max_num_evals=1e3,
    init_num_evals=100,
    max_queries=3000,
    adv_save_dir='',
    verbose=True,
    image_idx=None
):
    """
    HSJA攻击算法主函数（多标签版本）
    
    Args:
        model: 目标多标签分类模型，输出为[0,1]之间的概率值
        sample: 原始干净图像，numpy数组，形状为(H, W, C)
        clip_max: 像素值上限（默认1.0）
        clip_min: 像素值下限（默认0.0）
        constraint: 距离度量类型，'l2'或'linf'
        num_iterations: 迭代次数
        gamma: 二分搜索阈值系数
        target_label: 目标标签向量（有目标攻击），None表示无目标攻击
        target_image: 初始对抗样本（可选）
        stepsize_search: 步长搜索策略，'geometric_progression'（几何递减）
        max_num_evals: 每次迭代最大评估次数
        init_num_evals: 初始评估次数
        max_queries: 最大查询次数上限
        adv_save_dir: 对抗样本保存目录
        verbose: 是否打印详细信息
        image_idx: 图像索引（用于保存文件名）
        
    Returns:
        perturbed: 生成的对抗样本
        total_queries: 总查询次数
    """
    
    # 转换图像格式以适配模型输入 (H,W,C) -> (1,C,H,W)
    sample_tensor = torch.tensor(
        np.transpose(sample, (2, 0, 1))
    ).unsqueeze(0).cuda().float()
    
    print(f"Target label: {target_label}")
    
    # 获取模型的零标签输出（用于无目标攻击时的参考）
    # 模型输出经过阈值0.5二值化后乘以0，得到全零向量
    model_output = model(sample_tensor)
    zero_label = np.asarray(((model_output > 0.5) + 0).cpu()) * 0
    
    # 参数配置字典
    params = {
        'clip_max': clip_max,
        'clip_min': clip_min,
        'shape': sample.shape,
        'zero_label': zero_label,
        'target_label': target_label,
        'target_image': target_image,
        'constraint': constraint,
        'num_iterations': num_iterations,
        'gamma': gamma,
        'd': int(np.prod(sample.shape)),  # 图像总像素数
        'stepsize_search': stepsize_search,
        'max_num_evals': int(max_num_evals),
        'init_num_evals': init_num_evals,
        'max_queries': max_queries,
        'verbose': verbose,
        'adv_save_dir': adv_save_dir,
        'image_idx': image_idx
    }
    
    # 根据约束类型设置二分搜索阈值theta
    if params['constraint'] == 'l2':
        # L2约束: theta = gamma / sqrt(d)
        params['theta'] = params['gamma'] / np.sqrt(params['d'])
    else:
        # Linf约束: theta = gamma / d^2
        params['theta'] = params['gamma'] / (params['d'] ** 2)
    
    total_queries = 0
    
    # 创建保存目录（按查询次数分类）
    _create_save_directories(adv_save_dir)
    
    # 步骤1: 初始化对抗样本
    perturbed, queries_init = _initialize(model, sample, params)
    total_queries += queries_init
    
    if total_queries > params['max_queries']:
        print('Max queries reached during initialization')
        return perturbed, total_queries
    
    # 步骤2: 二分搜索将样本投影到决策边界
    perturbed_new, dist_post_update, queries_bs, is_adv = _binary_search_batch(
        sample, np.expand_dims(perturbed, 0), model, params
    )
    total_queries += queries_bs
    
    if total_queries > params['max_queries']:
        print('Max queries reached after binary search')
        return perturbed, total_queries
    
    if not is_adv:
        print("Failed to find boundary")
        return perturbed, total_queries
    else:
        print(f"Found boundary, used {total_queries} queries")
        perturbed = perturbed_new
    
    # 初始化距离和收敛检测变量
    dist = _compute_distance(perturbed, sample, constraint)
    no_improve_count = 0  # 连续未改善计数
    flag = 0
    save_stage = 0  # 保存阶段标记 (0:未保存, 1:已保存300次查询结果, 2:已保存3000次)
    
    # 主迭代循环
    with torch.no_grad():
        for iteration in range(params['num_iterations']):
            params['cur_iter'] = iteration + 1
            
            # 步骤3: 选择扰动幅度delta
            delta = _select_delta(params, dist_post_update)
            
            # 步骤4: 确定评估次数（随迭代次数增加而增加）
            num_evals = int(params['init_num_evals'] * np.sqrt(iteration + 1))
            num_evals = min(num_evals, params['max_num_evals'])
            
            # 步骤5: 近似梯度（蒙特卡洛估计）
            gradf = _approximate_gradient(model, perturbed, num_evals, delta, params)
            total_queries += params["init_num_evals"]
            
            # 确定更新方向
            if params['constraint'] == 'linf':
                update = np.sign(gradf)
            else:
                update = gradf
            
            # 步骤6: 几何递减搜索步长并更新样本
            if params['stepsize_search'] == 'geometric_progression':
                epsilon, queries_step = _geometric_progression_for_stepsize(
                    perturbed, update, dist, model, params
                )
                
                # 更新样本
                perturbed_new = _clip_image(perturbed + epsilon * update, clip_min, clip_max)
                
                # 二分搜索回到决策边界
                perturbed_new, dist_post_update, queries_bs, is_adv = _binary_search_batch(
                    sample, perturbed_new[None], model, params
                )
                
                total_queries += (queries_step + queries_bs)
                
                # 保存中间结果（按查询次数）
                _save_intermediate_results(
                    perturbed_new, total_queries, params, save_stage
                )
                
                if not is_adv:
                    print("Failed to maintain adversarial property")
                    _save_final_results(perturbed_new, params)
                    return perturbed, total_queries
                else:
                    print(f"Updated adv, used {total_queries} queries")
                    perturbed = perturbed_new
                    
                    if total_queries > params['max_queries']:
                        print('Max queries reached')
                        return perturbed, total_queries
            
            # 步骤7: 检查距离是否改善（收敛检测）
            new_dist = _compute_distance(perturbed, sample, constraint)
            
            # 更新连续未改善计数
            if new_dist > dist:
                no_improve_count += 1
                if flag == 0:
                    flag = 1
            else:
                no_improve_count = 0
                flag = 0
            
            # 如果连续5次未改善，提前终止
            if no_improve_count > 5:
                print('No improvement for 5 iterations, quitting')
                _save_final_results(perturbed, params)
                break
            
            dist = new_dist
            
            if verbose:
                print(f'Iteration: {iteration + 1}, {constraint} distance: {dist:.4f}')
            
            # 如果距离足够小，提前终止
            if dist < 5.0:
                _save_final_results(perturbed, params)
                return perturbed, total_queries
    
    return perturbed, total_queries


def _create_save_directories(save_dir):
    """创建保存目录结构"""
    if not save_dir:
        return
    for query_num in [300, 3000, 30000]:
        dir_path = os.path.join(save_dir, str(query_num))
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)


def _save_intermediate_results(perturbed, total_queries, params, save_stage):
    """保存中间结果（在特定查询次数节点）"""
    if not params['adv_save_dir'] or params['image_idx'] is None:
        return
    
    img_idx = params['image_idx']
    save_dir = params['adv_save_dir']
    
    if 300 <= total_queries < 3000 and save_stage == 0:
        path = os.path.join(save_dir, '300', f'{img_idx}_adv.png')
        imageio.imwrite(path, np.uint8(perturbed * 255.))
        return 1  # 更新stage
    elif total_queries >= 3000 and save_stage == 1:
        path = os.path.join(save_dir, '3000', f'{img_idx}_adv.png')
        imageio.imwrite(path, np.uint8(perturbed * 255.))
        return 2
    return save_stage


def _save_final_results(perturbed, params):
    """保存最终结果到所有目录"""
    if not params['adv_save_dir'] or params['image_idx'] is None:
        return
    
    img_idx = params['image_idx']
    save_dir = params['adv_save_dir']
    
    # 保存到300, 3000, 30000目录
    for query_num in [300, 3000, 30000]:
        path = os.path.join(save_dir, str(query_num), f'{img_idx}_adv.png')
        if not os.path.exists(path):
            imageio.imwrite(path, np.uint8(perturbed * 255.))


def _decision_function(model, images, params):
    """
    决策函数：判断样本是否为对抗样本
    
    对于多标签分类，检查模型输出是否与目标标签一致（有目标攻击）
    或与零标签一致（无目标攻击）
    
    Args:
        model: 目标模型
        images: 输入图像批次，形状为(N, H, W, C)
        params: 参数字典
        
    Returns:
        决策结果数组，1表示是对抗样本，0表示不是
    """
    images = _clip_image(images, params['clip_min'], params['clip_max'])
    
    # 转换维度 (N,H,W,C) -> (N,C,H,W) 并转为tensor
    images_tensor = torch.tensor(
        np.transpose(images, (0, 3, 1, 2))
    ).cuda().float()
    
    # 模型预测并二值化（>0.5为1，否则为0）
    prob = np.asarray(((model(images_tensor) > 0.5) + 0).cpu()).squeeze()
    
    if params['target_label'] is None:
        # 无目标攻击：检查是否全部变为零标签
        return np.all((prob == params['zero_label']), axis=1) + 0
    else:
        # 有目标攻击：检查是否与目标标签一致
        return (np.all((prob == params['target_label']), axis=1) + 0)


def _clip_image(image, clip_min, clip_max):
    """将图像像素值裁剪到指定范围"""
    return np.minimum(np.maximum(clip_min, image), clip_max)


def _compute_distance(x_ori, x_pert, constraint='l2'):
    """计算原始图像与对抗样本之间的距离"""
    if constraint == 'l2':
        return np.linalg.norm(x_ori - x_pert)
    elif constraint == 'linf':
        return np.max(abs(x_ori - x_pert))
    else:
        raise ValueError(f"Unknown constraint: {constraint}")


def _approximate_gradient(model, sample, num_evals, delta, params):
    """
    使用蒙特卡洛方法近似决策边界的梯度
    
    通过在样本周围随机采样并查询模型决策，估计边界法向量
    """
    clip_max, clip_min = params['clip_max'], params['clip_min']
    
    # 生成随机向量（服从正态分布或均匀分布）
    noise_shape = [num_evals] + list(params['shape'])
    if params['constraint'] == 'l2':
        rv = np.random.randn(*noise_shape)
    elif params['constraint'] == 'linf':
        rv = np.random.uniform(low=-1, high=1, size=noise_shape)
    
    # 归一化随机向量
    rv = rv / np.sqrt(np.sum(rv ** 2, axis=(1, 2, 3), keepdims=True))
    
    # 生成扰动样本
    perturbed = sample + delta * rv
    perturbed = _clip_image(perturbed, clip_min, clip_max)
    rv = (perturbed - sample) / delta  # 实际使用的方向向量
    
    # 查询模型决策
    decisions = _decision_function(model, perturbed, params)
    
    decision_shape = [len(decisions)] + [1] * len(params['shape'])
    
    # 将决策转换为+1/-1（对称化）
    fval = 2 * decisions.astype(float).reshape(decision_shape) - 1.0
    
    # 根据决策分布计算梯度估计
    if np.mean(fval) == 1.0:  # 所有样本都改变标签
        gradf = np.mean(rv, axis=0)
    elif np.mean(fval) == -1.0:  # 没有样本改变标签
        gradf = -np.mean(rv, axis=0)
    else:
        # 基线减法减少方差
        fval -= np.mean(fval)
        gradf = np.mean(fval * rv, axis=0)
    
    # 归一化梯度方向
    gradf = gradf / np.linalg.norm(gradf)
    return gradf


def _project(original_image, perturbed_images, alphas, params):
    """
    将对抗样本投影到原始样本与对抗样本之间的连线上
    用于二分搜索
    """
    alphas_shape = [len(alphas)] + [1] * len(params['shape'])
    alphas = alphas.reshape(alphas_shape)
    
    if params['constraint'] == 'l2':
        # L2约束：线性插值
        return (1 - alphas) * original_image + alphas * perturbed_images
    elif params['constraint'] == 'linf':
        # Linf约束：逐像素裁剪
        return _clip_image(
            perturbed_images,
            original_image - alphas,
            original_image + alphas
        )


def _binary_search_batch(original_image, perturbed_images, model, params):
    """
    二分搜索：将对抗样本投影回决策边界
    
    Returns:
        out_image: 边界上的对抗样本
        dist: 到原始样本的距离
        num_queries: 查询次数
        is_adv: 是否成功找到对抗样本
    """
    # 计算扰动后样本与原始样本的距离
    dists_post_update = np.array([
        _compute_distance(original_image, pert_img, params['constraint'])
        for pert_img in perturbed_images
    ])
    
    # 设置二分搜索的上下界
    if params['constraint'] == 'linf':
        highs = dists_post_update
        thresholds = np.minimum(dists_post_update * params['theta'], params['theta'])
    else:
        highs = np.ones(len(perturbed_images))
        thresholds = params['theta']
    
    lows = np.zeros(len(perturbed_images))
    num_queries = 0
    
    # 二分搜索直到收敛
    while np.max((highs - lows) / thresholds) > 1:
        num_queries += 1
        mids = (highs + lows) / 2.0
        mid_images = _project(original_image, perturbed_images, mids, params)
        
        # 查询模型决策
        decisions = _decision_function(model, mid_images, params)
        
        # 更新上下界
        lows = np.where(decisions == 0, mids, lows)
        highs = np.where(decisions == 1, mids, highs)
    
    # 使用上界作为最终输出
    out_images = _project(original_image, perturbed_images, highs, params)
    
    # 选择距离最小的样本
    dists = np.array([
        _compute_distance(original_image, out_img, params['constraint'])
        for out_img in out_images
    ])
    idx = np.argmin(dists)
    
    dist = dists_post_update[idx]
    out_image = out_images[idx]
    out_image = np.clip(out_image, 0, 1)
    
    # 验证结果
    out_tensor = torch.tensor(
        np.transpose(out_image, (2, 0, 1))
    ).unsqueeze(0).cuda().float()
    prob = np.asarray(((model(out_tensor) > 0.5) + 0).cpu())
    
    # 检查是否满足攻击条件
    if params['target_label'] is None:
        is_adv = np.all((prob == params['zero_label']), axis=1)
        status = "success" if is_adv else "fail"
        print(f"----Binary search {status}----")
        return out_image, dist, num_queries, is_adv
    else:
        is_adv = np.all((prob == params['target_label']), axis=1)
        status = "success" if is_adv else "fail"
        print(f"----Binary search {status}----")
        return out_image, dist, num_queries, is_adv


def _initialize(model, sample, params):
    """
    初始化对抗样本
    
    策略：
    1. 如果提供target_image，直接使用
    2. 否则，通过混合原始图像和随机噪声，使用二分搜索找到决策边界
    """
    num_evals = 0
    num_queries = 0
    
    if params['target_image'] is None:
        # 寻找使模型预测改变的最小随机噪声
        while True:
            num_queries += 1
            # 生成随机噪声
            random_noise = np.random.uniform(
                params['clip_min'], params['clip_max'], size=params['shape']
            )
            # 混合原始图像和噪声（混合比例0.8）
            blended_noise = 0.2 * sample + 0.8 * random_noise
            
            success = _decision_function(model, blended_noise[None], params)
            num_evals += 1
            
            if success:
                print('Initialization successful')
                break
            if num_evals > 200:
                break
            if num_evals >= 1e4:
                raise RuntimeError("Initialization failed! Use a misclassified image as target_image")
        
        # 二分搜索找到刚好使预测改变的最小混合比例
        low, high = 0.0, 1.0
        while high - low > 0.001:
            num_queries += 1
            mid = (high + low) / 2.0
            blended = (1 - mid) * sample + mid * random_noise
            success = _decision_function(model, blended[None], params)
            
            if success:
                high = mid
            else:
                low = mid
        
        initialization = (1 - high) * sample + high * random_noise
    else:
        initialization = params['target_image']
        print("----Using provided target image----")
    
    return initialization, num_queries


def _geometric_progression_for_stepsize(x, update, dist, model, params):
    """
    使用几何递减策略搜索合适的步长epsilon
    
    从较大步长开始，不断减半直到样本保持对抗性
    """
    # 初始步长与当前距离和迭代次数相关
    epsilon = dist / np.sqrt(params['cur_iter'])
    num_queries = 0
    
    def is_adversarial(eps):
        """检查给定步长是否保持对抗性"""
        new_x = x + eps * update
        return _decision_function(model, new_x[None], params)
    
    # 几何递减直到满足条件或达到最大尝试次数
    while not is_adversarial(epsilon):
        epsilon /= 2.0
        num_queries += 1
        if num_queries > 10:
            break
    
    return epsilon, num_queries


def _select_delta(params, dist_post_update):
    """
    选择梯度近似的扰动幅度delta
    
    策略：
    - 第一次迭代使用固定值0.1
    - 后续迭代根据距离和维度自适应调整
    """
    if params['cur_iter'] == 1:
        delta = 0.1 * (params['clip_max'] - params['clip_min'])
    else:
        if params['constraint'] == 'l2':
            delta = np.sqrt(params['d']) * params['theta'] * dist_post_update
        elif params['constraint'] == 'linf':
            delta = params['d'] * params['theta'] * dist_post_update
    
    return delta


if __name__ == "__main__":
    # 示例用法
    print("HSJA Multi-label Attack Implementation")
    print("Usage: from hsja_multilabel import hsja_multilabel")
