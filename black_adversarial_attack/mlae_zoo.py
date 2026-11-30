# -*- coding: UTF-8 -*-
#zhijian chen 2025.12.02
import os
import numpy as np
import logging
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torchvision import transforms, datasets
import imageio
from numba import jit
import math
import time
import scipy.misc
import os
import sys
from PIL import Image
import gc
from multiprocessing import Pool


class MLZOO(object):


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
        eps = kwargs['eps']
        p = kwargs['p']
        iter_num = kwargs['iter_num']
        pop_size = kwargs['pop_size']
        generation = kwargs['generation']
        batch_size = kwargs['batch_size']
        x_adv = []
        norm2=[]
        success = 0
        nchannels,img_rows, img_cols,  = x_list.shape[1:4]
        count = 0

        use_cuda = True
        use_log = False
        use_tanh = False
        targeted = True
        solver = "adam"

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        for i in range(len(x_list)):
            if i ==1 :

                #原始标签是-1，1。这里变成0，1标签，原始图像（3，448，448）npy,这里需要变成（1，3，448，448）
                binary_labels = np.where(y_target[i] == -1, 0, 1)
                sq_x = x_list[i].reshape(1, 3, 448, 448)
                y_ori = np.where(y[i] == -1, 0, 1)

                target_label = np.argwhere(y_target[i] > 0)



                zoo_y_target = np.expand_dims(binary_labels, axis=0)
                print('zoo_y_target is ', zoo_y_target)

                zoo_x = sq_x.transpose(0, 2, 3, 1)


                adv, n_queries = attack(zoo_x, zoo_y_target, self.model, targeted, use_log, use_tanh, solver,iter_num)


                print('n_queries:',n_queries,'\n')

                x_adv_tem = adv.transpose(2, 0, 1)

                r = x_adv_tem - x_list[i]
                # 取出 RGB 通道并范围调整（0-400以适配原图RGB范围）
                r_rgb = (r + 1) * 200  # 假设原始值在0到1之间，这里调整到0到400的范围
                r_rgb = np.clip(r_rgb, 0, 400)  # 限制在0-400之间
                # 创建网格
                x_grid = np.linspace(0, 447, 448)  # x轴
                y_grid = np.linspace(0, 447, 448)  # y轴
                x_grid, y_grid = np.meshgrid(x_grid, y_grid)

                # 创建图形
                fig = plt.figure(figsize=(15, 10))

                # 红色层
                ax1 = fig.add_subplot(231, projection='3d')
                ax1.plot_surface(x_grid, y_grid, r_rgb[0], color='red')
                ax1.set_zlim(-1, 1)
                ax1.set_title('Red Layer')

                # 绿色层
                ax2 = fig.add_subplot(232, projection='3d')
                ax2.plot_surface(x_grid, y_grid, r_rgb[1], color='green')
                ax2.set_zlim(-1, 1)
                ax2.set_title('Green Layer')

                # 蓝色层
                ax3 = fig.add_subplot(233, projection='3d')
                ax3.plot_surface(x_grid, y_grid, r_rgb[2], color='blue')
                ax3.set_zlim(-1, 1)
                ax3.set_title('Blue Layer')

                # 显示图形
                plt.tight_layout()
                plt.show()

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
                adv_pred_match_target = np.all((pred == y_target[i]), axis=1)
                if adv_pred_match_target:
                    print('确实成功')
                    img = Image.fromarray(np.uint8(x_adv_tem * 255).transpose(1, 2, 0), 'RGB')
                    img.save('./zoo/{}_adv.png'.format(i))
                    img_loaded = Image.open('./zoo/{}_adv.png'.format(i))

                    # 如果需要将图像转换为 NumPy 数组（归一化到 [0, 1]）
                    img_array = np.array(img_loaded).transpose(2, 0, 1) / 255.0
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
        print(np.mean(norm2) )
        # return x_adv , count, np.mean(norm2)
        #



################### attack Function  ###########################


def get_decision(x, y):
    x = (x>0.5)+0

    y = (y>0.5)+0

    if (x == y).all():
        return True
    return False



def get_loss( output, y_target):
    output=output.cpu().numpy()
    y_target = y_target.cpu().numpy()
    y_tar = np.argwhere(y_target.squeeze() != 0).flatten()
    pred_x = (output > 0.5) + 0
    p = np.copy(np.asarray(output))
    q = np.zeros(p.shape) + 0.5
    fit = p - q
    # print(fit)
    fit[:, y_tar] = -fit[:, y_tar]
    fit[np.where(fit < 0)] = 0
    loss = np.sum(fit, axis=1)
    # print('dang qian loss',loss)
    return loss



@jit(nopython=True)
def coordinate_ADAM(losses, indice, grad, hess, batch_size, mt_arr, vt_arr, real_modifier, adam_epoch, up, down, step_size,beta1, beta2, proj):
  for i in range(batch_size):
    grad[i] = (losses[i*2+1] - losses[i*2+2]) / 0.1
    #默认grad[i] = (losses[i*2+1] - losses[i*2+2]) / 0.0002但是无效
  # ADAM update
  mt = mt_arr[indice]
  mt = beta1 * mt + (1 - beta1) * grad
  mt_arr[indice] = mt
  vt = vt_arr[indice]
  vt = beta2 * vt + (1 - beta2) * (grad * grad)
  vt_arr[indice] = vt
  epoch = adam_epoch[indice]
  corr = (np.sqrt(1 - np.power(beta2,epoch))) / (1 - np.power(beta1, epoch))
  m = real_modifier.reshape(-1)
  old_val = m[indice]
  old_val -= step_size * corr * mt / (np.sqrt(vt) + 1e-8)
  # set it back to [-0.5, +0.5] region
  # if proj:
  #   old_val = np.maximum(np.minimum(old_val, up[indice]), down[indice])
  m[indice] = old_val
  adam_epoch[indice] = epoch + 1

@jit(nopython=True)
def coordinate_ADAM1(losses, indice, grad, hess, batch_size, mt_arr, vt_arr, real_modifier, adam_epoch, up, down, step_size,beta1, beta2, proj):
  # for i in range(batch_size):
  #   grad[i] = (losses[i*2+1] - losses[i*2+2]) / 0.0002
  # ADAM update
  mt = mt_arr[indice]
  mt = beta1 * mt + (1 - beta1) * grad

  # print('mt duo da',mt)
  mt_arr[indice] = mt
  vt = vt_arr[indice]
  vt = beta2 * vt + (1 - beta2) * (grad * grad)

  # print('vt duo da',vt)
  vt_arr[indice] = vt
  epoch = adam_epoch[indice]
  corr = (np.sqrt(1 - np.power(beta2,epoch))) / (1 - np.power(beta1, epoch))
  # print('corr shi duo shao',corr)
  m = real_modifier.reshape(-1)
  old_val = m[indice]

  old_val -= step_size * corr * mt / (np.sqrt(vt) + 1e-8)
  m[indice] = old_val
  adam_epoch[indice] = epoch + 1


@jit(nopython=True)
def coordinate_Newton(losses, indice, grad, hess, batch_size, mt_arr, vt_arr, real_modifier, adam_epoch, up, down,
                      step_size, beta1, beta2, proj):
    cur_loss = losses[0]
    for i in range(batch_size):
        grad[i] = (losses[i * 2 + 1] - losses[i * 2 + 2]) / 0.0002
        hess[i] = (losses[i * 2 + 1] - 2 * cur_loss + losses[i * 2 + 2]) / (0.0001 * 0.0001)
    hess[hess < 0] = 1.0
    hess[hess < 0.1] = 0.1
    m = real_modifier.reshape(-1)
    old_val = m[indice]
    old_val -= step_size * grad / hess
    # set it back to [-0.5, +0.5] region
    if proj:
        old_val = np.maximum(np.minimum(old_val, up[indice]), down[indice])
    m[indice] = old_val


def loss_run(input, target, model, modifier, use_tanh, use_log, targeted, confidence, const):
    if use_tanh:
        # print(modifier[0].shape)
        # print(torch.sum(modifier[0]))
        pert_out = torch.tanh(input + modifier) / 2
    else:
        pert_out = torch.clip((input + modifier) ,0,1)
        # pert_out = (input + modifier)

    output = model(pert_out.permute(0, 3, 1, 2).float())
    if use_tanh:
        loss1 = torch.sum(torch.square(pert_out - torch.tanh(input) / 2), dim=(1, 2, 3))
    else:
        # loss1 = torch.sum(torch.square(pert_out - input), dim=(1, 2, 3))
        loss1 = torch.norm((pert_out - input), p=2, dim=(1, 2, 3))
    loss2 = get_loss(output,target) *const
    # print(loss2)
    # print(loss1)
    l2 = loss1.detach().cpu().numpy()

    loss = loss1.detach().cpu().numpy() + loss2

    return loss, l2, loss2, output.detach().cpu().numpy(), pert_out.detach().cpu().numpy()


def l2_attack(input, target, model, targeted, use_log, use_tanh, solver, max_quries,reset_adam_after_found=True, abort_early=True,
              batch_size=50, max_iter=1000, const=1, confidence=0.0, early_stop_iters=1000, binary_search_steps=1,
              step_size=1, adam_beta1=0.9, adam_beta2=0.999):
    #const控制loss的系数，设置为1更直观看到2范数和适应度
    #batch是估计方向向量的个数建议50-100
    #binary_search_steps可以理解为尝试次数
    #step_size是优化器的步长默认0.01但是无法成功，建议1
    #ADAM优化步长默认0.0002无效   建议0.1
    #求导步长默认0.0001无效    建议0.5
    early_stop_iters = early_stop_iters if early_stop_iters != 0 else max_iter // 10
    print(input.shape)
    ori_sample = input.transpose(0, 3, 1, 2)
    input = torch.from_numpy(input).cuda()
    ori_sample = torch.from_numpy(ori_sample).float().cuda()

    target = torch.from_numpy(target).cuda()

    ori_label = ((model(ori_sample)>0.5)+0).squeeze()


    #获取全部元素的个数
    # var_len = input.view(-1).size()[0]
    var_len = input.reshape(-1).size()[0]

    # var_len = 1
    modifier_up = np.zeros(var_len, dtype=np.float32)
    modifier_down = np.zeros(var_len, dtype=np.float32)
    real_modifier = torch.zeros(input.size(), dtype=torch.float32).cuda()

    mt = np.zeros(var_len, dtype=np.float32)
    vt = np.zeros(var_len, dtype=np.float32)
    adam_epoch = np.ones(var_len, dtype=np.int32)
    grad = np.zeros(batch_size, dtype=np.float32)
    hess = np.zeros(batch_size, dtype=np.float32)

    out_best_attack = input.clone()

    out_bestscore = -1

    if use_tanh:
        input = torch.atanh(input * 1.99999)

    if not use_tanh:
        # modifier_up = 1 - input.clone().detach().view(-1).cpu().numpy()
        # modifier_down = 0 - input.clone().detach().view(-1).cpu().numpy()
        modifier_up = 1 - input.clone().detach().reshape(-1).cpu().numpy()
        modifier_down = 0 - input.clone().detach().reshape(-1).cpu().numpy()

    def compare(x, y):
        if x.shape==y.shape:
            x = (x > 0.5) + 0
            y = (y > 0.5) + 0
            if (x == y).all():
                return True
            else:
                return False
        else:
            print('x , y not match')

####################  YUAN SHI   ######################
    with torch.no_grad():
        qnum = 0
        for step in range(binary_search_steps):
            bestl2 = 1e10
            prev = 1e6
            bestscore =ori_label.cpu().numpy()
            last_loss2 = 100.0
            # reset ADAM status
            mt.fill(0)
            vt.fill(0)
            adam_epoch.fill(1)
            stage = 0

            for iter in range(max_iter):
                if (iter + 1) % 10 == 0:
                    loss, l2, loss2, _, __ = loss_run(input, target, model, real_modifier, use_tanh, use_log, targeted,
                                                      confidence, const)
                    print(qnum)

                    print("[STATS][L2] iter = {}, loss = {:.5f}, loss1 = {:.5f}, loss2 = {:.5f}".format(iter + 1, loss[0],
                                                                                                        l2[0], loss2[0]))
                    sys.stdout.flush()

                var_list = np.array(range(0, var_len), dtype=np.int32)
                indice = var_list[np.random.choice(var_list.size, batch_size, replace=False)]
                var = np.repeat(real_modifier.detach().cpu().numpy(), batch_size * 2 + 1, axis=0)
                for i in range(batch_size):
                    var[i * 2 + 1].reshape(-1)[indice[i]] += 0.5
                    #defult = 0.0001无效      0.5有效
                    var[i * 2 + 2].reshape(-1)[indice[i]] -= 0.5

                var = torch.from_numpy(var)
                var = var.view((-1,) + input.size()[1:]).cuda()

                losses, l2s, losses2, scores, pert_images = loss_run(input, target, model, var, use_tanh, use_log, targeted,
                                                                     confidence, const)

                qnum += batch_size*2
                if qnum >max_quries:
                    print('over max quries: fail')
                    return pert_images[0], qnum

                if losses2[0] ==0:
                    print('Success, qury:',qnum)
                    return pert_images[0], qnum


                real_modifier_numpy = real_modifier.clone().detach().cpu().numpy()
                if solver == "adam":
                    coordinate_ADAM(losses2, indice, grad, hess, batch_size, mt, vt, real_modifier_numpy, adam_epoch,
                                    modifier_up, modifier_down, step_size, adam_beta1, adam_beta2, proj=not use_tanh)


                    real_modifier_numpy.reshape(real_modifier.shape)

                    real_modifier = torch.from_numpy(real_modifier_numpy).cuda()

                    out_best_attack+=torch.from_numpy(real_modifier_numpy).cuda()

                    out_best_attack = torch.clip(out_best_attack,0,1)

                if losses2[0] < last_loss2:
                    last_loss2 = losses2[0]

                if losses2[0] == 0.0 and last_loss2 != 0.0 and stage == 0:
                    if reset_adam_after_found:
                        mt.fill(0)
                        vt.fill(0)
                        adam_epoch.fill(1)
                    stage = 1
                if abort_early and (iter + 1) % early_stop_iters == 0:
                    if losses[0] > prev * .9999:
                        print("Early stopping because there is no improvement")
                        break
                    prev = losses[0]

                if l2s[0] < bestl2:
                    bestl2 = l2s[0]

    return out_best_attack.cpu().numpy()[0], qnum


def generate_data(test_loader, targeted, samples, start):
    inputs = []
    targets = []
    num_label = 10
    cnt = 0
    for i, data in enumerate(test_loader):
        if cnt < samples:
            if i > start:
                data, label = data[0], data[1]
                if targeted:
                    seq = range(num_label)
                    for j in seq:
                        if j == label.item():
                            continue
                        inputs.append(data[0].numpy())
                        targets.append(np.eye(num_label)[j])
                else:
                    inputs.append(data[0].numpy())
                    targets.append(np.eye(num_label)[label.item()])
                cnt += 1
            else:
                continue
        else:
            break

    inputs = np.array(inputs)
    targets = np.array(targets)

    return inputs, targets


def attack(inputs, targets, model, targeted, use_log, use_tanh, solver,iter_num):

    attack, qnum = l2_attack(np.expand_dims(inputs[0], 0), np.expand_dims(targets[0], 0), model, targeted, use_log,
                                  use_tanh, solver, iter_num)
    return np.array(attack), qnum


