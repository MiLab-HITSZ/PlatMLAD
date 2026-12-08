# -*- coding: UTF-8 -*-
#zhijian chen 2025.12.02
import os
import numpy as np
import logging
import torch
import gc
from multiprocessing import Pool
from ml_liw_model.train  import criterion
from PIL import Image
import imageio
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torchvision.transforms as transforms
class MLSQ(object):
    def __init__(self, model):
        self.model = model

    def generate_np(self, x_list, **kwargs):
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        logging.info('prepare attack')

        self.clip_max = kwargs['clip_max']
        self.clip_min = kwargs['clip_min']
        y_target = kwargs['y_target']
        y = kwargs['y']
        # eps = kwargs['eps']
        eps = 0.05
        p = kwargs['p']
        iter_num = kwargs['iter_num']
        batch_size = kwargs['batch_size']

        x_adv = []
        norm2=[]
        success = 0
        success_5k = 0
        count = 0
        count5k = []
        count1w = []
        count2w = []


        for i in range(len(x_list)):
            # if i==0:

                binary_labels = np.where(y_target[i] == -1, 0, 1)
                sq_x = x_list[i].reshape(1, 3, 448, 448)
                y_ori = np.where(y[i] == -1, 0, 1)

                print('ori label is: ', np.argwhere(y[i] > 0).flatten())
                print('final label: ', np.argwhere(binary_labels > 0).flatten())

                n_queries, x_adv, flag1 = square_attack_linf(self.model, sq_x,binary_labels, eps ,10000 ,p)

                print('n_queries:',n_queries,'\n')

                x_adv_tem = x_adv.squeeze()

                # imageio.imwrite('./sq/{}_adv.tiff'.format(i), (x_adv_tem*255).transpose(1, 2, 0), format='TIFF')
#
#                 # x_adv_tem = x_adv1
# ######################           draw   r          ############################################################################
#                 r = x_adv_tem - x_list[i]
#                 r_rgb = r
#                 # 创建网格
#                 x_grid = np.linspace(0, 447, 448)  # x轴
#                 y_grid = np.linspace(0, 447, 448)  # y轴
#                 x_grid, y_grid = np.meshgrid(x_grid, y_grid)
#                 # 创建图形
#                 fig = plt.figure(figsize=(15, 10), dpi=500)
#                 # 红色层
#                 ax1 = fig.add_subplot(231, projection='3d')
#                 ax1.plot_surface(x_grid, y_grid, r_rgb[0], color='red', alpha=0.5, rstride=5, cstride=5)
#                 ax1.set_zlim(-1, 1)
#                 ax1.set_title('Red Layer')
#                 # 绿色层
#                 ax2 = fig.add_subplot(232, projection='3d')
#                 ax2.plot_surface(x_grid, y_grid, r_rgb[1], color='green', alpha=0.5, rstride=5, cstride=5)
#                 ax2.set_zlim(-1, 1)
#                 ax2.set_title('Green Layer')
#                 # 蓝色层
#                 ax3 = fig.add_subplot(233, projection='3d')
#                 ax3.plot_surface(x_grid, y_grid, r_rgb[2], color='blue', alpha=0.5, rstride=5, cstride=5)
#                 ax3.set_zlim(-1, 1)
#                 ax3.set_title('Blue Layer')
# #################################################################################################
#
#                 # 生成随机扰动数据
#
#                 perturbation_data = r.copy() # 生成尺寸为(3, 448, 448)的随机数据
#                 # 提取每个通道的扰动
#                 perturbation1 = perturbation_data[0]
#                 perturbation2 = perturbation_data[1]
#                 perturbation3 = perturbation_data[2]
#
#                 # 创建画布和子图
#                 fig, axs = plt.subplots(2, 2, figsize=(12, 10))
#                 # 直方图
#                 axs[0, 1].hist(perturbation_data.flatten(), bins=50, color='b', alpha=0.7)
#                 axs[0, 1].set_title('Histogram of Perturbation Values')
#                 axs[0, 1].set_xlabel('Value Range')
#                 axs[0, 1].set_ylabel('Frequency')
#                 # 热图
#                 heatmap_data = np.mean(perturbation_data, axis=0)  # 计算三通道的均值
#                 cax = axs[1, 0].imshow(heatmap_data, cmap='hot', interpolation='nearest')
#                 axs[1, 0].set_title('Heatmap of Perturbation')
#                 plt.colorbar(cax, ax=axs[1, 0])
#                 # 隐藏空的子图
#                 axs[1, 1].axis('off')
#                 plt.tight_layout()
#                 # plt.show()
# ##############################################################################################################


                print('this is {} final:'.format(i),np.linalg.norm((x_adv_tem-x_list[i]).flatten(),ord=np.inf), np.linalg.norm((x_adv_tem-x_list[i]).flatten(),ord=2))

                with torch.no_grad():
                    if torch.cuda.is_available():
                        adv_pred = self.model(
                            torch.tensor(np.expand_dims(x_adv_tem, axis=0), dtype=torch.float32).cuda()).cpu()
                    else:
                        adv_pred = self.model(torch.tensor(np.expand_dims(x_adv_tem, axis=0), dtype=torch.float32))
                adv_pred = np.asarray(adv_pred)
                pred = adv_pred.copy()
                pred[pred >= (0.5 + 0)] = 1
                pred[pred < (0.5 + 0)] = -1
                print('pred',pred,'y_target[i]',y_target[i])

                adv_pred_match_target = np.all((pred == y_target[i]), axis=1)
                if adv_pred_match_target:
                    Q_n = n_queries
                    count += Q_n
                    if Q_n <= 5000:
                        count5k.append(Q_n)
                        count1w.append(Q_n)
                        count2w.append(Q_n)
                    elif 5000 < Q_n <= 10000:
                        # count5k.append(0)
                        count1w.append(Q_n)
                        count2w.append(Q_n)
                    # elif 10000 < Q_n <= 20000:
                    #     # count5k.append(0)
                    #     # count1w.append(0)
                    #     count2w.append(Q_n)



                    # img = Image.fromarray(np.uint8(x_adv_tem * 255.0).transpose(1, 2, 0), 'RGB')
                    # img.save('./sq/{}_adv.png'.format(i))
                    # img_loaded = Image.open('./sq/{}_adv.png'.format(i))
                    #
                    # # 如果需要将图像转换为 NumPy 数组（归一化到 [0, 1]）
                    # img_array = np.array(img_loaded).transpose( 2, 0,1) / 255.0
                    #

                    imageio.imwrite('./sq/{}_adv.tiff'.format(i), x_adv_tem.transpose(1, 2, 0), format='TIFF')

                    img = imageio.imread('./sq/{}_adv.tiff'.format(i))
                    img_array = np.array(img).transpose(2, 0, 1)
                    print(img_array.shape, np.max(img_array), np.min(img_array))


                    print('确实成功', 'float', np.linalg.norm((x_adv_tem).flatten(), ord=2), np.count_nonzero(x_adv_tem-x_list[i]),'img',
                          np.linalg.norm((img_array).flatten(), ord=2))
                    with torch.no_grad():
                        if torch.cuda.is_available():
                            adv_pred = self.model(
                                torch.tensor(np.expand_dims(img_array, axis=0), dtype=torch.float32).cuda()).cpu()
                        else:
                            adv_pred = self.model(torch.tensor(np.expand_dims(img_array, axis=0), dtype=torch.float32))
                    adv_pred = np.asarray(adv_pred)
                    pred = adv_pred.copy()
                    pred[pred >= (0.5 + 0)] = 1
                    pred[pred < (0.5 + 0)] = -1
                    adv_pred_match_target = np.all((pred == y_target[i]), axis=1)
                    if adv_pred_match_target:
                        print('仍然成功')
                        if n_queries <= 5000:
                            success_5k += 1

                    else:
                        print('失败')
                    #
                    #

                    # if fs == 1:
                    success = success + 1
                    count += n_queries
                    # norm2.append(np.linalg.norm((x_adv_tem - x_list[i]).flatten(), ord=2))
                    norm2.append(np.linalg.norm((x_adv_tem - x_list[i]).flatten(), ord=2))
                    print('add this', np.mean(norm2))
                # x_adv.append(x_adv_tem)

                logging.info('Successfully generated adversarial examples on '+str(success)+' of '+str(batch_size)+' instances')
        # print('batch count',count)
        print('countall', count, '\ncount5k', len(count5k), '\ncount1w', len(count1w), '\ncount2w', len(count2w))
        print('all sucess ave q', count / success, 'count5k_aveq', sum(count5k) / len(count5k), 'count1w_aveq',
              sum(count1w) / len(count1w), 'count2wave', sum(count2w) / len(count2w))
        print('all sucess 5k', sum(count5k) / len(count5k), 'succes 5 k',success_5k)
        print(np.mean(norm2) )
        # return x_adv , count, np.mean(norm2)
        #



################### attack Function  ###########################
def p_selection(p_init, it, n_iters):
    """ Piece-wise constant schedule for p (the fraction of pixels changed on every iteration). """
    it = int(it / n_iters * 10000)

    if 10 < it <= 50:
        p = p_init / 2
    elif 50 < it <= 200:
        p = p_init / 4
    elif 200 < it <= 500:
        p = p_init / 8
    elif 500 < it <= 1000:
        p = p_init / 16
    elif 1000 < it <= 2000:
        p = p_init / 32
    elif 2000 < it <= 4000:
        p = p_init / 64
    elif 4000 < it <= 6000:
        p = p_init / 128
    elif 6000 < it <= 8000:
        p = p_init / 256
    elif 8000 < it <= 10000:
        p = p_init / 512
    else:
        p = p_init

    return p

def pseudo_gaussian_pert_rectangles(x, y):
    delta = np.zeros([x, y])
    x_c, y_c = x // 2 + 1, y // 2 + 1

    counter2 = [x_c - 1, y_c - 1]
    for counter in range(0, max(x_c, y_c)):
        delta[max(counter2[0], 0):min(counter2[0] + (2 * counter + 1), x),
        max(0, counter2[1]):min(counter2[1] + (2 * counter + 1), y)] += 1.0 / (counter + 1) ** 2

        counter2[0] -= 1
        counter2[1] -= 1

    delta /= np.sqrt(np.sum(delta ** 2, keepdims=True))

    return delta

def meta_pseudo_gaussian_pert(s):
    delta = np.zeros([s, s])
    n_subsquares = 2
    if n_subsquares == 2:
        delta[:s // 2] = pseudo_gaussian_pert_rectangles(s // 2, s)
        delta[s // 2:] = pseudo_gaussian_pert_rectangles(s - s // 2, s) * (-1)
        delta /= np.sqrt(np.sum(delta ** 2, keepdims=True))
        if np.random.rand(1) > 0.5: delta = np.transpose(delta)

    elif n_subsquares == 4:
        delta[:s // 2, :s // 2] = pseudo_gaussian_pert_rectangles(s // 2, s // 2) * np.random.choice([-1, 1])
        delta[s // 2:, :s // 2] = pseudo_gaussian_pert_rectangles(s - s // 2, s // 2) * np.random.choice([-1, 1])
        delta[:s // 2, s // 2:] = pseudo_gaussian_pert_rectangles(s // 2, s - s // 2) * np.random.choice([-1, 1])
        delta[s // 2:, s // 2:] = pseudo_gaussian_pert_rectangles(s - s // 2, s - s // 2) * np.random.choice([-1, 1])
        delta /= np.sqrt(np.sum(delta ** 2, keepdims=True))

    return delta

def get_loss(model, x, y_tar, evaluation):
    output = model(torch.tensor(x).float().cuda()).cpu().detach().numpy()
    pred_x = (output>0.5)+0
    p = np.copy(np.asarray(output))
    q = np.zeros(p.shape) + 0.5
    fit = p-q
    # print(fit)
    fit[:, y_tar] = -fit[:, y_tar]
    fit[np.where(fit < 0)] = 0
    loss = np.sum(fit, axis=1)
    evaluation += 1
    # print('dang qian loss',loss)
    return loss,evaluation

def square_attack_linf(model, x ,y_target, eps, n_iters, p_init):
    print('eps={}'.format(eps),'p_init={}'.format(p_init),'n_iters={}'.format(n_iters))
    """ The Linf square attack """

    np.random.seed(1000000)  # important to leave it here as well

    y_tar = np.argwhere(y_target.squeeze() != 0).flatten()
    min_val, max_val = 0, 1

    evaluation_num = 0
    c, h, w = x.shape[1:]
    # w, h, c = x.shape[1:]
    n_features = c * h * w

    # [c, 1, w], i.e. vertical stripes work best for untargeted attacks
    init_delta = np.random.choice([-eps, eps], size=[x.shape[0], c, 1, w])
    #初始化扰动生成初始对抗样本
    x_best = np.clip(x + init_delta, min_val, max_val)
    loss_min, evaluation_num = get_loss(model, x_best, y_tar,evaluation_num )

    updates = 0


    for i_iter in range(n_iters - 1):

        # if evaluation_num >500:
        #     print('final loss = {}'.format(loss))



        idx_to_fool = [0]
        x_curr, x_best_curr, y_curr = x[idx_to_fool], x_best[idx_to_fool], y_target
        loss_min_curr = loss_min[idx_to_fool]
        deltas = x_best_curr - x_curr
        p = p_selection(p_init, i_iter, n_iters)

        for i_img in range(x_best_curr.shape[0]):
            s = int(round(np.sqrt(p * n_features / c)))
            s = min(max(s, 1), h - 1)  # at least c x 1 x 1 window is taken and at most c x h-1 x h-1
            center_h = np.random.randint(0, h - s)
            center_w = np.random.randint(0, w - s)
            x_curr_window = x_curr[i_img, :, center_h:center_h + s, center_w:center_w + s]
            x_best_curr_window = x_best_curr[i_img, :, center_h:center_h + s, center_w:center_w + s]
            # prevent trying out a delta if it doesn't change x_curr (e.g. an overlapping patch)
            #计算差异的绝对值，并检查该差异是否小于 10 ** -7。这个操作用于判断二者是否“几乎相等”。
            while np.sum(np.abs(np.clip(x_curr_window + deltas[i_img, :, center_h:center_h + s, center_w:center_w + s],
                                        min_val, max_val) - x_best_curr_window) < 10 ** -7) == c * s * s:
                #如果不是完全不变的框就随机选择一个±0.05
                deltas[i_img, :, center_h:center_h + s, center_w:center_w + s] = np.random.choice([-eps, eps],
                                                                                                  size=[c, 1, 1])
        x_new = np.clip(x_curr + deltas, min_val, max_val)

        loss , evaluation_num= get_loss(model, x_new, y_tar,evaluation_num)
        updates += 1 if loss < loss_min_curr else 0
        # print('查询次数{},当前的loss={}'.format(evaluation_num, loss),'{}'.format('Yes' if loss < loss_min_curr else 'NO'))

        if loss ==0:
            print('sucess and final loss = {}'.format(loss),'Updates = {}'.format(updates))
            return evaluation_num, x_new,1


        idx_improved = loss < loss_min_curr
        loss_min[idx_to_fool] = idx_improved * loss + ~idx_improved * loss_min_curr
        idx_improved = np.reshape(idx_improved, [-1, *[1]*len(x.shape[:-1])])
        x_best[idx_to_fool] = idx_improved * x_new + ~idx_improved * x_best_curr

    print('fail{}'.format(loss_min))
    return evaluation_num, x_best,0


def square_attack_l2(model, x, y_target, eps, n_iters, p_init):
    """ The L2 square attack """
    print('The L2 square attack eps={}'.format(eps),'p_init={}'.format(p_init),'n_iters={}'.format(n_iters))

    np.random.seed(0)
    y_tar = np.argwhere(y_target.squeeze() != 0).flatten()
    evaluation_num = 0

    min_val, max_val = 0, 1
    c, h, w = x.shape[1:]
    n_features = c * h * w

    ### initialization
    delta_init = np.zeros(x.shape)
    s = h // 5
    sp_init = (h - s * 5) // 2
    center_h = sp_init + 0
    for counter in range(h // s):
        center_w = sp_init + 0
        for counter2 in range(w // s):
            delta_init[:, :, center_h:center_h + s, center_w:center_w + s] += meta_pseudo_gaussian_pert(s).reshape(
                [1, 1, s, s]) * np.random.choice([-1, 1], size=[x.shape[0], c, 1, 1])
            center_w += s
        center_h += s

    x_best = np.clip(x + delta_init / np.sqrt(np.sum(delta_init ** 2, axis=(1, 2, 3), keepdims=True)) * eps, 0, 1)

    loss_min, evaluation_num = get_loss(model, x_best, y_tar, evaluation_num)


    s_init = int(np.sqrt(p_init * n_features / c))
    metrics = np.zeros([n_iters, 7])


    for i_iter in range(n_iters):
        idx_to_fool = [0]

        x_curr, x_best_curr,y_curr = x[idx_to_fool], x_best[idx_to_fool], y_target
        loss_min_curr = loss_min[idx_to_fool]
        delta_curr = x_best_curr - x_curr

        p = p_selection(p_init, i_iter, n_iters)
        s = max(int(round(np.sqrt(p * n_features / c))), 3)

        if s % 2 == 0:
            s += 1

        s2 = s + 0
        ### window_1
        center_h = np.random.randint(0, h - s)
        center_w = np.random.randint(0, w - s)
        new_deltas_mask = np.zeros(x_curr.shape)
        new_deltas_mask[:, :, center_h:center_h + s, center_w:center_w + s] = 1.0

        ### window_2
        center_h_2 = np.random.randint(0, h - s2)
        center_w_2 = np.random.randint(0, w - s2)
        new_deltas_mask_2 = np.zeros(x_curr.shape)
        new_deltas_mask_2[:, :, center_h_2:center_h_2 + s2, center_w_2:center_w_2 + s2] = 1.0
        norms_window_2 = np.sqrt(
            np.sum(delta_curr[:, :, center_h_2:center_h_2 + s2, center_w_2:center_w_2 + s2] ** 2, axis=(-2, -1),
                   keepdims=True))

        ### compute total norm available
        curr_norms_window = np.sqrt(
            np.sum(((x_best_curr - x_curr) * new_deltas_mask) ** 2, axis=(2, 3), keepdims=True))
        curr_norms_image = np.sqrt(np.sum((x_best_curr - x_curr) ** 2, axis=(1, 2, 3), keepdims=True))
        mask_2 = np.maximum(new_deltas_mask, new_deltas_mask_2)
        norms_windows = np.sqrt(np.sum((delta_curr * mask_2) ** 2, axis=(2, 3), keepdims=True))

        ### create the updates
        new_deltas = np.ones([x_curr.shape[0], c, s, s])
        new_deltas = new_deltas * meta_pseudo_gaussian_pert(s).reshape([1, 1, s, s])
        new_deltas *= np.random.choice([-1, 1], size=[x_curr.shape[0], c, 1, 1])
        old_deltas = delta_curr[:, :, center_h:center_h + s, center_w:center_w + s] / (1e-10 + curr_norms_window)
        new_deltas += old_deltas
        new_deltas = new_deltas / np.sqrt(np.sum(new_deltas ** 2, axis=(2, 3), keepdims=True)) * (
            np.maximum(eps ** 2 - curr_norms_image ** 2, 0) / c + norms_windows ** 2) ** 0.5
        delta_curr[:, :, center_h_2:center_h_2 + s2, center_w_2:center_w_2 + s2] = 0.0  # set window_2 to 0
        delta_curr[:, :, center_h:center_h + s, center_w:center_w + s] = new_deltas + 0  # update window_1


        x_new = x_curr + delta_curr / np.sqrt(np.sum(delta_curr ** 2, axis=(1, 2, 3), keepdims=True)) * eps
        x_new = np.clip(x_new, min_val, max_val)


        loss, evaluation_num = get_loss(model, x_new, y_tar, evaluation_num)
        if loss ==0:
            print('sucess and final loss = {}'.format(loss))
            return evaluation_num, x_new,1



        idx_improved = loss < loss_min_curr
        loss_min[idx_to_fool] = idx_improved * loss + ~idx_improved * loss_min_curr


        idx_improved = np.reshape(idx_improved, [-1, *[1] * len(x.shape[:-1])])
        x_best[idx_to_fool] = idx_improved * x_new + ~idx_improved * x_best_curr

    print('fail')
    return evaluation_num, x_best, 0