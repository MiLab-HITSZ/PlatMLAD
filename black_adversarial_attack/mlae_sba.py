# -*- coding: UTF-8 -*-
#zhijian chen 2025.12.02
import os
import numpy as np
import logging
import torch
import gc
from mpl_toolkits.mplot3d import Axes3D
from multiprocessing import Pool
from ml_liw_model.train  import criterion
from PIL import Image
# from attacks.sba import SimBA
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision.transforms as transforms

import torchvision.transforms as trans
import math
from scipy.fftpack import dct, idct


class MLSBA(object):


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
        count5k = []
        count1w = []
        count2w = []

        attacker = SimBA(self.model, 'voc', 448)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


        for i in range(len(x_list)):
            # if i==0:
                #原始标签是-1，1。这里变成0，1标签，原始图像（3，448，448）npy,这里需要变成（1，3，448，448）
                binary_labels = np.where(y_target[i] == -1, 0, 1)
                sq_x = x_list[i].reshape(1, 3, 448, 448)
                y_ori = np.where(y[i] == -1, 0, 1)
                target_label = np.argwhere(y_target[i] > 0)

                print('ori label is: ', np.argwhere(y[i] > 0).flatten())
                print('final label: ', target_label.flatten())


                # print(binary_labels,target_label,'\n',sq_x.shape,eps,p,iter_num)


                target_label = np.argwhere(y_target[i] > 0)
                images = torch.tensor(sq_x).to(device)

                x_adv,n_queries = attacker.simba_single(images, binary_labels, num_iters=10000, epsilon=0.3, targeted=False)


                print('n_queries:',n_queries,'\n')

                x_adv_tem = x_adv.cpu().numpy()

                # x_adv_tem = x_adv1

                # r = x_adv_tem - x_list[i]
                # # 取出 RGB 通道并范围调整（0-400以适配原图RGB范围）
                # r_rgb = (r + 1) * 200  # 假设原始值在0到1之间，这里调整到0到400的范围
                # r_rgb = np.clip(r_rgb, 0, 400)  # 限制在0-400之间
                # # 创建网格
                # x_grid = np.linspace(0, 447, 448)  # x轴
                # y_grid = np.linspace(0, 447, 448)  # y轴
                # x_grid, y_grid = np.meshgrid(x_grid, y_grid)
                #
                # # 创建图形
                # fig = plt.figure(figsize=(15, 10))
                #
                # # 红色层
                # ax1 = fig.add_subplot(231, projection='3d')
                # ax1.plot_surface(x_grid, y_grid, r_rgb[0], color='red')
                # ax1.set_zlim(-1, 1)
                # ax1.set_title('Red Layer')
                #
                # # 绿色层
                # ax2 = fig.add_subplot(232, projection='3d')
                # ax2.plot_surface(x_grid, y_grid, r_rgb[1], color='green')
                # ax2.set_zlim(-1, 1)
                # ax2.set_title('Green Layer')
                #
                # # 蓝色层
                # ax3 = fig.add_subplot(233, projection='3d')
                # ax3.plot_surface(x_grid, y_grid, r_rgb[2], color='blue')
                # ax3.set_zlim(-1, 1)
                # ax3.set_title('Blue Layer')
                #
                # # 显示图形
                # plt.tight_layout()
                # plt.show()
                #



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
                    success+=1


                    img = Image.fromarray(np.uint8(x_adv_tem * 255).transpose(1, 2, 0), 'RGB')
                    img.save('./sba/{}_adv.png'.format(i))
                    # img.save('./sq/{}_adv.png'.format(i))
                    img_loaded = Image.open('./sba/{}_adv.png'.format(i))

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
                    elif 10000 < Q_n <= 20000:
                        # count5k.append(0)
                        # count1w.append(0)
                        count2w.append(Q_n)



                    # 如果需要将图像转换为 NumPy 数组（归一化到 [0, 1]）
                    img_array = np.array(img_loaded).transpose(2, 0, 1) / 255.0

                    print('确实成功', 'float', np.linalg.norm((x_adv_tem).flatten(), ord=2),np.count_nonzero(x_adv_tem-x_list[i]), 'img',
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
                    else:
                        print('失败')
                # if fs == 1:

                    count += n_queries
                    norm2.append(np.linalg.norm((x_adv_tem - x_list[i]).flatten(), ord=2))
                    print('add this',np.mean(norm2))
                # x_adv.append(x_adv_tem)

                logging.info('Successfully generated adversarial examples on '+str(success)+' of '+str(batch_size)+' instances')
        # print('batch count',count)
        print('countall', count, '\ncount5k', len(count5k), '\ncount1w', len(count1w), '\ncount2w', len(count2w))
        print('all sucess ave q', count / success, 'count5k_aveq', sum(count5k) / len(count5k), 'count1w_aveq',
              sum(count1w) / len(count1w), 'count2wave', sum(count2w) / len(count2w))


        print(np.mean(norm2))
        # return x_adv , count, np.mean(norm2)
        #


def get_label(arr):
    index = np.argwhere(arr.reshape((-1)) > 0.5).reshape((-1))
    return np.array(index)

def get_decision(pred, y_target):
    y = get_label(y_target).reshape((-1))
    if len(pred) == len(y):
        if (pred == y).all():
            return torch.tensor([[False]])
    return torch.tensor([[True]])

class SimBA:

    def __init__(self, model, dataset, image_size):
        self.model = model
        self.dataset = dataset
        self.image_size = image_size

    def expand_vector(self, x, size):
        batch_size = x.size(0)
        x = x.view(-1, size, size, 3)
        z = torch.zeros(batch_size, self.image_size, self.image_size, 3)
        z[:, :size, :size, :] = x
        return z
    # 用于获取相应标签的置信度，为实现多标签各种方式的攻击，改为与目标标签作loss函数

    def get_probs(self, x, y):
        output = self.model(x).cpu()
        print(output)
        print(output - y)
        probs = torch.tensor([torch.sum((output - y) ** 2)], dtype=torch.double)
        return probs
        # return torch.diag(probs).squeeze(0)

    def get_fit(self, x, y_tar,evaluation_num):
        output = self.model(x).cpu().detach().numpy()
        p = np.copy(np.asarray(output))
        q = np.zeros(p.shape) + 0.5
        fit = p - q
        # print(fit)
        fit[:, y_tar] = -fit[:, y_tar]
        fit[np.where(fit < 0)] = 0
        fitness = np.sum(fit, axis=1)
        evaluation_num +=1

        return fitness,evaluation_num

    # 获取标签
    def get_preds(self, x):
        output = self.model.get_prob_(x).cpu()
        print('out', output)
        print('labe;', get_label(output))
        return get_label(output)

    def simba_single(self, x, y, num_iters=1000, epsilon=0.3, targeted=False):
        ##set seed
        torch.manual_seed(123)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(123)
        np.random.seed(123)
        # print(type(x)) torch.Size([1, 3, 448, 448])
        x_ori = x
        evaluation_num = 0

        y_tar = np.argwhere(y.squeeze() != 0).flatten()
        # print('final label: ', y_tar)
        loss,evaluation_num = self.get_fit(x, y_tar,evaluation_num)
        # print('need reduce label finess:',loss)
        n_dims = x.squeeze().reshape(1, -1)

        perm = torch.randperm(n_dims.shape[1])

        last_prob = loss
        print('initial loss is :', last_prob)

        youxiao = 0
        old_loss = 10
        flag = 0
        buchenggong = 0
        gaidong = 0


        for i in range(num_iters):

            if evaluation_num > num_iters or gaidong > 3010:
                print('max queris break!')
                return x.squeeze(), evaluation_num
            if last_prob == 0:

                print('already adv,save! buchenggoong = {}'.format(buchenggong))
                return x.squeeze(), evaluation_num

            else:
                diff = torch.zeros(n_dims.shape[1])
                diff[perm[i]] = epsilon
                # print(torch.sum(diff))
                # print(x.shape)
                # print((diff.view(x.size()).cuda()).shape)
                left_prob,evaluation_num = self.get_fit((x - diff.view(x.size()).cuda()).clamp(0, 1), y_tar,evaluation_num)

                if (left_prob < last_prob):
                    gaidong += 1
                    x = (x - diff.view(x.size()).cuda()).clamp(0, 1)
                    # print('chenggong zuo',i)
                    youxiao += 1
                    last_prob = left_prob
                else:

                    right_prob ,evaluation_num = self.get_fit((x + diff.view(x.size()).cuda()).clamp(0, 1), y_tar,evaluation_num)
                    if (right_prob < last_prob):
                        gaidong += 1
                        x = (x + diff.view(x.size()).cuda()).clamp(0, 1)
                        # print('chenggong you', i)
                        youxiao += 1
                        last_prob = right_prob
                    else:
                        buchenggong+=1


            if i % 200 == 0:
                # print('{} check'.format(i),last_prob)
                if last_prob < old_loss:
                    old_loss = last_prob.copy()
                    flag = 0
                else:
                    flag += 1
                if flag > 1:
                    # print('NO BETTER!, now flag',flag)
                    return x.squeeze(), evaluation_num

        # print('final loss:',last_prob)
        lm = x - x_ori
        lmm = np.linalg.norm(np.asarray(lm.cpu()))
        # print('norm l2:', lmm)
        return x.squeeze(), evaluation_num

    # runs simba on a batch of images <images_batch> with true labels (for untargeted attack) or target labels
    # (for targeted attack) <labels_batch>
    def simba_batch(self, images_batch, labels_batch, max_iters, freq_dims, stride, epsilon, linf_bound=0.0,
                    order='rand', targeted=False, pixel_attack=False, log_every=1):
        batch_size = 1
        image_size = 448
        assert self.image_size == image_size
        # sample a random ordering for coordinates independently per batch element
        if order == 'rand':
            indices = torch.randperm(3 * freq_dims * freq_dims)[:max_iters]
        elif order == 'diag':
            indices = diagonal_order(image_size, 3)[:max_iters]
        elif order == 'strided':
            indices = block_order(image_size, 3, initial_size=freq_dims, stride=stride)[:max_iters]
        else:
            indices = block_order(image_size, 3)[:max_iters]
        if order == 'rand':
            expand_dims = freq_dims
        else:
            expand_dims = image_size
        n_dims = 3 * expand_dims * expand_dims
        x = torch.zeros(batch_size, n_dims)
        # logging tensors
        probs = torch.zeros(batch_size, max_iters)
        succs = torch.zeros(batch_size, max_iters)
        queries = torch.zeros(batch_size, max_iters)
        l2_norms = torch.zeros(batch_size, max_iters)
        linf_norms = torch.zeros(batch_size, max_iters)
        prev_probs = self.get_probs(images_batch, labels_batch)
        # preds = self.get_preds(images_batch)
        if pixel_attack:
            trans = lambda z: z
        else:
            trans = lambda z: block_idct(z, block_size=image_size, linf_bound=linf_bound)
        remaining_indices = torch.arange(0, batch_size).long()
        for k in range(max_iters):
            dim = indices[k]
            expanded = (images_batch[[0]] + trans(self.expand_vector(x[[0]], expand_dims))).clamp(0, 1)
            perturbation = trans(self.expand_vector(x, expand_dims))
            l2_norms[:, k] = perturbation.view(batch_size, -1).norm(2, 1)
            linf_norms[:, k] = perturbation.view(batch_size, -1).abs().max(1)[0]
            preds_next = self.get_preds(expanded)
            # if len(preds_next) == 0:
            #     print(666)
            #     return expanded, probs, succs, queries, l2_norms, linf_norms
            preds = preds_next
            if targeted:
                # remaining = preds.ne(labels_batch)
                remaining = get_decision(preds, labels_batch)
            else:
                print(preds)
                print(labels_batch)
                print(get_decision(preds, labels_batch))

                remaining = preds.eq(labels_batch)
            # check if all images are misclassified and stop early

            if remaining.sum() == 0:
                adv = (images_batch + trans(self.expand_vector(x, expand_dims))).clamp(0, 1)
                probs_k = self.get_probs(adv, labels_batch)
                probs[:, k:] = probs_k.unsqueeze(1).repeat(1, max_iters - k)
                succs[:, k:] = torch.ones(batch_size, max_iters - k)
                queries[:, k:] = torch.zeros(batch_size, max_iters - k)
                break

            remaining_indices = torch.arange(0, batch_size)[remaining[0]].long()
            if k > 0:
                succs[:, k - 1] = ~remaining
            diff = torch.zeros(remaining.sum(), n_dims)
            diff[:, dim] = epsilon
            left_vec = x[[0]] - diff
            right_vec = x[[0]] + diff
            # trying negative direction
            adv = (images_batch[[0]] + trans(self.expand_vector(left_vec, expand_dims))).clamp(0, 1)
            left_probs = self.get_probs(adv, labels_batch[[0]])
            queries_k = torch.zeros(batch_size)
            # increase query count for all images
            queries_k[[0]] += 1
            if targeted:
                improved = left_probs.lt(prev_probs[[0]])
            else:
                improved = left_probs.lt(prev_probs[[0]])
            # only increase query count further by 1 for images that did not improve in adversarial loss
            if improved.sum() < remaining_indices.size(0):
                queries_k[remaining_indices[~improved]] += 1
            # try positive directions
            adv = (images_batch[[0]] + trans(self.expand_vector(right_vec, expand_dims))).clamp(0, 1)
            right_probs = self.get_probs(adv, labels_batch[[0]])
            if targeted:
                right_improved = right_probs.lt(torch.max(prev_probs[[0]], left_probs))
            else:
                right_improved = right_probs.lt(torch.min(prev_probs[[0]], left_probs))
            probs_k = torch.tensor(prev_probs.clone(), dtype=torch.double)
            # update x depending on which direction improved
            if improved.sum() > 0:
                left_indices = remaining_indices[improved]
                left_mask_remaining = improved.unsqueeze(1).repeat(1, n_dims)
                x[[0]] = left_vec[left_mask_remaining].view(-1, n_dims)
                probs_k[[0]] = left_probs[improved]
            if right_improved.sum() > 0:
                right_indices = remaining_indices[right_improved]
                right_mask_remaining = right_improved.unsqueeze(1).repeat(1, n_dims)
                x[[0]] = right_vec[right_mask_remaining].view(-1, n_dims)
                probs_k[[0]] = right_probs[right_improved]
            probs[:, k] = probs_k
            queries[:, k] = queries_k
            prev_probs = probs[:, k]
            if (k + 1) % log_every == 0 or k == max_iters - 1:
                print('Iteration %d: queries = %.4f, prob = %.4f, remaining = %.4f' % (
                    k + 1, queries.sum(1).mean(), probs[:, k].mean(), remaining.float().mean()))
        expanded = (images_batch + trans(self.expand_vector(x, expand_dims))).clamp(0, 1)
        preds = self.get_preds(expanded)
        if targeted:
            # remaining = preds.ne(labels_batch)
            remaining = get_decision(preds, labels_batch)
        else:
            remaining = preds.eq(labels_batch)
        succs[:, max_iters - 1] = ~remaining
        return expanded, probs, succs, queries, l2_norms, linf_norms



# mean and std for different datasets
IMAGENET_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGENET_TRANSFORM = trans.Compose([
    trans.Resize(256),
    trans.CenterCrop(224),
    trans.ToTensor()])

VOC_SIZE = 448
VOC_MEAN = [0.485, 0.456, 0.406]
VOC_STD = [0.229, 0.224, 0.225]
VOC_TRANSFORM = trans.Compose([
    trans.Resize(448),
    trans.ToTensor()])

INCEPTION_SIZE = 299
INCEPTION_TRANSFORM = trans.Compose([
    trans.Resize(342),
    trans.CenterCrop(299),
    trans.ToTensor()])

CIFAR_SIZE = 32
CIFAR_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR_STD = [0.2023, 0.1994, 0.2010]
CIFAR_TRANSFORM = trans.Compose([
    trans.ToTensor()])

MNIST_SIZE = 28
MNIST_MEAN = [0.5]
MNIST_STD = [1.0]
MNIST_TRANSFORM = trans.Compose([
    trans.ToTensor()])

# reverses the normalization transformation
def invert_normalization(imgs, dataset):
    if dataset == 'imagenet':
        mean = IMAGENET_MEAN
        std = IMAGENET_STD
    elif dataset == 'cifar':
        mean = CIFAR_MEAN
        std = CIFAR_STD
    elif dataset == 'mnist':
        mean = MNIST_MEAN
        std = MNIST_STD
    imgs_trans = imgs.clone()
    if len(imgs.size()) == 3:
        for i in range(imgs.size(0)):
            imgs_trans[i, :, :] = imgs_trans[i, :, :] * std[i] + mean[i]
    else:
        for i in range(imgs.size(1)):
            imgs_trans[:, i, :, :] = imgs_trans[:, i, :, :] * std[i] + mean[i]
    return imgs_trans

# applies the normalization transformations
def apply_normalization(imgs, dataset):
    if dataset == 'imagenet':
        mean = IMAGENET_MEAN
        std = IMAGENET_STD
    elif dataset == 'voc':
        mean = VOC_MEAN
        std = VOC_STD
    elif dataset == 'cifar':
        mean = CIFAR_MEAN
        std = CIFAR_STD
    elif dataset == 'mnist':
        mean = MNIST_MEAN
        std = MNIST_STD
    else:
        mean = [0, 0, 0]
        std = [1, 1, 1]
    imgs_tensor = imgs.clone()
    if dataset == 'mnist':
        imgs_tensor = (imgs_tensor - mean[0]) / std[0]
    else:
        if imgs.dim() == 3:
            for i in range(imgs_tensor.size(0)):
                imgs_tensor[i, :, :] = (imgs_tensor[i, :, :] - mean[i]) / std[i]
        else:
            for i in range(imgs_tensor.size(1)):
                imgs_tensor[:, i, :, :] = (imgs_tensor[:, i, :, :] - mean[i]) / std[i]
    return imgs_tensor

# get most likely predictions and probabilities for a set of inputs
def get_preds(model, inputs, dataset_name, correct_class=None, batch_size=25, return_cpu=True):
    num_batches = int(math.ceil(inputs.size(0) / float(batch_size)))
    softmax = torch.nn.Softmax()
    all_preds, all_probs = None, None
    transform = trans.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    for i in range(num_batches):
        upper = min((i + 1) * batch_size, inputs.size(0))
        input = apply_normalization(inputs[(i * batch_size):upper], dataset_name)
        input_var = torch.autograd.Variable(input.cuda(), volatile=True)
        output = softmax.forward(model.forward(input_var))
        if correct_class is None:
            prob, pred = output.max(1)
        else:
            prob, pred = output[:, correct_class], torch.autograd.Variable(torch.ones(output.size()) * correct_class)
        if return_cpu:
            prob = prob.data.cpu()
            pred = pred.data.cpu()
        else:
            prob = prob.data
            pred = pred.data
        if i == 0:
            all_probs = prob
            all_preds = pred
        else:
            all_probs = torch.cat((all_probs, prob), 0)
            all_preds = torch.cat((all_preds, pred), 0)
    return all_preds, all_probs

# get least likely predictions and probabilities for a set of inputs
def get_least_likely(model, inputs, dataset_name, batch_size=25, return_cpu=True):
    num_batches = int(math.ceil(inputs.size(0) / float(batch_size)))
    softmax = torch.nn.Softmax()
    all_preds, all_probs = None, None
    transform = trans.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    for i in range(num_batches):
        upper = min((i + 1) * batch_size, inputs.size(0))
        input = apply_normalization(inputs[(i * batch_size):upper], dataset_name)
        input_var = torch.autograd.Variable(input.cuda(), volatile=True)
        output = softmax.forward(model.forward(input_var))
        prob, pred = output.min(1)
        if return_cpu:
            prob = prob.data.cpu()
            pred = pred.data.cpu()
        else:
            prob = prob.data
            pred = pred.data
        if i == 0:
            all_probs = prob
            all_preds = pred
        else:
            all_probs = torch.cat((all_probs, prob), 0)
            all_preds = torch.cat((all_preds, pred), 0)
    return all_preds, all_probs

# defines a diagonal order
# order is fixed across diagonals but are randomized across channels and within the diagonal
# e.g.
# [1, 2, 5]
# [3, 4, 8]
# [6, 7, 9]
def diagonal_order(image_size, channels):
    x = torch.arange(0, image_size).cumsum(0)
    order = torch.zeros(image_size, image_size)
    for i in range(image_size):
        order[i, :(image_size - i)] = i + x[i:]
    for i in range(1, image_size):
        reverse = order[image_size - i - 1].index_select(0, torch.LongTensor([i for i in range(i-1, -1, -1)]))
        order[i, (image_size - i):] = image_size * image_size - 1 - reverse
    if channels > 1:
        order_2d = order
        order = torch.zeros(channels, image_size, image_size)
        for i in range(channels):
            order[i, :, :] = 3 * order_2d + i
    return order.view(1, -1).squeeze().long().sort()[1]

# defines a block order, starting with top-left (initial_size x initial_size) submatrix
# expanding by stride rows and columns whenever exhausted
# randomized within the block and across channels
# e.g. (initial_size=2, stride=1)
# [1, 3, 6]
# [2, 4, 9]
# [5, 7, 8]
def block_order(image_size, channels, initial_size=1, stride=1):
    order = torch.zeros(channels, image_size, image_size)
    total_elems = channels * initial_size * initial_size
    perm = torch.randperm(total_elems)
    order[:, :initial_size, :initial_size] = perm.view(channels, initial_size, initial_size)
    for i in range(initial_size, image_size, stride):
        num_elems = channels * (2 * stride * i + stride * stride)
        perm = torch.randperm(num_elems) + total_elems
        num_first = channels * stride * (stride + i)
        order[:, :(i+stride), i:(i+stride)] = perm[:num_first].view(channels, -1, stride)
        order[:, i:(i+stride), :i] = perm[num_first:].view(channels, stride, -1)
        total_elems += num_elems
    return order.view(1, -1).squeeze().long().sort()[1]

# zeros all elements outside of the top-left (block_size * ratio) submatrix for every block
def block_zero(x, block_size=8, ratio=0.5):
    z = torch.zeros(x.size())
    num_blocks = int(x.size(2) / block_size)
    mask = torch.zeros(x.size(0), x.size(1), block_size, block_size)
    mask[:, :, :int(block_size * ratio), :int(block_size * ratio)] = 1
    for i in range(num_blocks):
        for j in range(num_blocks):
            z[:, :, (i * block_size):((i + 1) * block_size), (j * block_size):((j + 1) * block_size)] = x[:, :, (i * block_size):((i + 1) * block_size), (j * block_size):((j + 1) * block_size)] * mask
    return z

# applies DCT to each block of size block_size
def block_dct(x, block_size=8, masked=False, ratio=0.5):
    z = torch.zeros(x.size())
    num_blocks = int(x.size(2) / block_size)
    mask = np.zeros((x.size(0), x.size(1), block_size, block_size))
    mask[:, :, :int(block_size * ratio), :int(block_size * ratio)] = 1
    for i in range(num_blocks):
        for j in range(num_blocks):
            submat = x[:, :, (i * block_size):((i + 1) * block_size), (j * block_size):((j + 1) * block_size)].numpy()
            submat_dct = dct(dct(submat, axis=2, norm='ortho'), axis=3, norm='ortho')
            if masked:
                submat_dct = submat_dct * mask
            submat_dct = torch.from_numpy(submat_dct)
            z[:, :, (i * block_size):((i + 1) * block_size), (j * block_size):((j + 1) * block_size)] = submat_dct
    return z

# applies IDCT to each block of size block_size
def block_idct(x, block_size=8, masked=False, ratio=0.5, linf_bound=0.0):
    z = torch.zeros(x.size())
    num_blocks = int(x.size(2) / block_size)
    mask = np.zeros((x.size(0), x.size(1), block_size, block_size))
    if type(ratio) != float:
        for i in range(x.size(0)):
            mask[i, :, :int(block_size * ratio[i]), :int(block_size * ratio[i])] = 1
    else:
        mask[:, :, :int(block_size * ratio), :int(block_size * ratio)] = 1
    for i in range(num_blocks):
        for j in range(num_blocks):
            submat = x[:, :, (i * block_size):((i + 1) * block_size), (j * block_size):((j + 1) * block_size)].numpy()
            if masked:
                submat = submat * mask
            z[:, :, (i * block_size):((i + 1) * block_size), (j * block_size):((j + 1) * block_size)] = torch.from_numpy(idct(idct(submat, axis=3, norm='ortho'), axis=2, norm='ortho'))
    if linf_bound > 0:
        return z.clamp(-linf_bound, linf_bound)
    else:
        return z

class Logger:
    def __init__(self, path):
        self.path = path
        if path != '':
            folder = '/'.join(path.split('/')[:-1])
            if not os.path.exists(folder):
                os.makedirs(folder)

    def print(self, message):
        print(message)
        if self.path != '':
            with open(self.path, 'a') as f:
                f.write(message + '\n')
                f.flush()


def dense_to_onehot(y_test, n_cls):
    y_test_onehot = np.zeros([len(y_test), n_cls], dtype=bool)
    y_test_onehot[np.arange(len(y_test)), y_test] = True
    return y_test_onehot

