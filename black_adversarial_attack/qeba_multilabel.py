"""
QEBA (Query-Efficient Boundary-based Attack) for Multi-label Classification
基于空间变换子空间的QEBA攻击算法实现（多标签版本）

QEBA核心思想：
- 利用图像梯度的局部相似性，在低维子空间进行随机采样
- 通过双线性插值将低维扰动上采样到原始图像空间
- 显著减少查询次数，提高攻击效率

基于: Li et al. "QEBA: Query-Efficient Boundary-Based Blackbox Attack"
适配: 多标签分类场景（标签输出为二值向量）
"""

from __future__ import absolute_import, division, print_function
import numpy as np
import torch
import imageio
import os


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


def qeba_multilabel(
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
    max_num_evals=1e4,
    init_num_evals=100,
    max_queries=3000,
    adv_save_dir='',
    verbose=True,
    image_idx=None,
    low_dim_shape=(224, 224, 3)  # QEBA特有：低维子空间形状
):
    """
    QEBA攻击算法主函数（多标签版本）
    
    与HSJA的主要区别：
    - 在approximate_gradient中使用低维子空间采样+双线性插值
    - 通过空间变换减少查询次数，提高效率
    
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
        low_dim_shape: 低维子空间形状，默认(224, 224, 3)，用于QEBA的空间变换
        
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
    model_output = model(sample_tensor)
    zero_label = np.asarray(((model_output > 0.5) + 0).cpu()) * 0
    
    # 参数配置字典
    params = {
        'clip_max': clip_max,
        'clip_min': clip_min,
        'shape': sample.shape,           # 原始高维空间形状 (448, 448, 3)
        'shape_low': low_dim_shape,      # QEBA特有：低维子空间形状 (224, 224, 3)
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
        params['theta'] = params['gamma'] / np.sqrt(params['d'])
    else:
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
            
            # 步骤5: QEBA特有 - 在低维子空间近似梯度（空间变换子空间方法）
            gradf = _approximate_gradient_qeba(model, perturbed, num_evals, delta, params)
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
                save_stage = _save_intermediate_results(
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
        return save_stage
    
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


def _approximate_gradient_qeba(model, sample, num_evals, delta, params):
    """
    QEBA特有的梯度近似方法 - 空间变换子空间（Spatial Transformed Subspace）
    
    核心思想：
    1. 在低维子空间（如224x224）采样随机向量
    2. 使用双线性插值上采样到高维空间（如448x448）
    3. 利用图像梯度的局部相似性减少查询次数
    
    与HSJA的区别：
    - HSJA: 直接在原始高维空间采样
    - QEBA: 在低维空间采样 + 插值上采样
    
    Args:
        model: 目标模型
        sample: 当前对抗样本
        num_evals: 评估次数（采样数）
        delta: 扰动幅度
        params: 参数字典（包含shape_low低维形状）
        
    Returns:
        gradf: 估计的梯度方向（归一化）
    """
    clip_max, clip_min = params['clip_max'], params['clip_min']
    
    # Step 1: 在低维子空间生成随机向量
    # noise_shape = [num_evals, low_H, low_W, C]
    noise_shape = [num_evals] + list(params['shape_low'])
    
    if params['constraint'] == 'l2':
        # 在低维空间采样标准正态分布随机向量
        rv_low = np.random.randn(*noise_shape)
        
        # Step 2: 双线性插值上采样到高维空间
        # 转换格式: (N, H, W, C) -> (N, C, H, W) 适配PyTorch
        rv_ten = torch.tensor(np.transpose(rv_low, (0, 3, 1, 2)))
        
        # 使用双线性插值上采样到原始图像尺寸（如448x448）
        high_h, high_w = params['shape'][0], params['shape'][1]
        rv_ten = torch.nn.functional.interpolate(
            rv_ten, 
            size=[high_h, high_w], 
            mode='bilinear', 
            align_corners=True
        )
        
        # 转换回numpy格式: (N, C, H, W) -> (N, H, W, C)
        rv = np.transpose(rv_ten.numpy(), (0, 2, 3, 1))
        
    elif params['constraint'] == 'linf':
        # Linf约束：均匀分布采样（当前实现与HSJA类似）
        rv = np.random.uniform(low=-1, high=1, size=[num_evals] + list(params['shape']))
    else:
        raise ValueError(f"Unknown constraint: {params['constraint']}")
    
    # Step 3: 归一化随机向量（单位长度）
    rv = rv / np.sqrt(np.sum(rv ** 2, axis=(1, 2, 3), keepdims=True))
    
    # Step 4: 生成扰动样本并裁剪
    perturbed = sample + delta * rv
    perturbed = _clip_image(perturbed, clip_min, clip_max)
    
    # 重新计算实际使用的方向向量（考虑裁剪影响）
    rv = (perturbed - sample) / delta
    
    # Step 5: 查询模型决策
    decisions = _decision_function(model, perturbed, params)
    decision_shape = [len(decisions)] + [1] * len(params['shape'])
    
    # Step 6: 蒙特卡洛梯度估计（对称化）
    # 将决策{0,1}转换为{-1,+1}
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
    
    # Step 7: 归一化梯度方向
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
            # 生成随机噪声并混合（混合比例0.8）
            random_noise = np.random.uniform(
                params['clip_min'], params['clip_max'], size=params['shape']
            )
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
        if num_queries > 20:  # QEBA允许更多尝试（原为10）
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
    print("QEBA Multi-label Attack Implementation")
    print("Usage: from qeba_multilabel import qeba_multilabel")
    print("\nKey difference from HSJA:")
    print("- Uses low-dimensional subspace sampling (e.g., 224x224) with bilinear interpolation")
    print("- More query-efficient for high-dimensional images")
    print("\nExample:")
    print("  result = qeba_multilabel(model, image, low_dim_shape=(224, 224, 3))")
