import torch
import torch.nn as nn
import torch.nn.functional as F
# Parts of these codes are from: https://github.com/Linfeng-Tang/SeAFusion
import math
class Sobelxy(nn.Module):
    def __init__(self):
        super(Sobelxy, self).__init__()
        kernelx = [[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]]
        kernely = [[1, 2, 1],
                   [0, 0, 0],
                   [-1, -2, -1]]
        kernelx = torch.FloatTensor(kernelx).unsqueeze(0).unsqueeze(0)
        kernely = torch.FloatTensor(kernely).unsqueeze(0).unsqueeze(0)
        self.weightx = nn.Parameter(data=kernelx, requires_grad=False).cuda()
        self.weighty = nn.Parameter(data=kernely, requires_grad=False).cuda()

    def forward(self, x):
        b, c, w, h = x.shape
        batch_list = []
        for i in range(b):
            tensor_list = []
            for j in range(c):
                sobelx_0 = F.conv2d(torch.unsqueeze(torch.unsqueeze(x[i, j, :, :], 0), 0), self.weightx, padding=1)
                sobely_0 = F.conv2d(torch.unsqueeze(torch.unsqueeze(x[i, j, :, :], 0), 0), self.weighty, padding=1)
                add_0 = torch.abs(sobelx_0) + torch.abs(sobely_0)
                tensor_list.append(add_0)

            batch_list.append(torch.stack(tensor_list, dim=1))

        return torch.cat(batch_list, dim=0)


def definition(imgf):


    M, N = imgf.shape[-2:]

    diffx = imgf[:, :, :-1] - imgf[:, :, 1:]  # x方向差分
    diffy = imgf[:, :, :-1] - imgf[:, :, 1:]  # y方向差分
    # 计算梯度幅度
    grad = torch.sqrt((diffx ** 2 + diffy ** 2) / 2)

    # 计算平均梯度
    Grad = torch.sum(grad, dim=(-2, -1)) / ((M - 1) * (N - 1))


    return 1 - Grad



class Definition(nn.Module):
    def __init__(self):
        super(Definition, self).__init__()
    def forward(self,img):
        loss=definition(img)
        return loss
    

def Edge_Intensity(imgf):

    B, C, M, N = imgf.shape

    sobel_w = torch.tensor([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=imgf.dtype, device=imgf.device)
    sobel_h = sobel_w.transpose(0, 1)  # 3,3


    sobel_w = sobel_w.view(1, 1, 3, 3)  #  1,1,3,3
    sobel_h = sobel_h.view(1, 1, 3, 3) #  1,1,3,3

    sobel_w = sobel_w.repeat(B, C, 1, 1)
    sobel_h = sobel_h.repeat(B, C, 1, 1)

    gx = F.conv2d(imgf, sobel_w, padding=1)
    gy = F.conv2d(imgf, sobel_h, padding=1)


    g = torch.sqrt(gx ** 2 + gy ** 2)


    Edgein = g.mean()

    return 1-Edgein

class edge_Intensity(nn.Module):
    def __init__(self):
        super(edge_Intensity, self).__init__()
    def forward(self,img):
        loss=Edge_Intensity(img)
        return loss

def metricXydeas( img1, img2, fuse):
        B, C, M, N = img1.shape
        # 创建Sobel滤波器
        flt1 = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=img1.dtype, device=img1.device)
        flt2 = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=img1.dtype, device=img1.device)
        flt1 = flt1.view(1, 1, 3, 3)
        flt2 = flt2.view(1, 1, 3, 3)
        flt1 = flt1.repeat(B, C, 1, 1)
        flt2 = flt2.repeat(B, C, 1, 1)
        # 应用Sobel滤波器
        fuseX = F.conv2d(fuse, flt1, padding=1, groups=1)
        fuseY = F.conv2d(fuse, flt2, padding=1, groups=1)
        fuseG = torch.sqrt(fuseX ** 2 + fuseY ** 2 + 1e-6)  # 添加小值避免除以零

        fuseA = torch.atan2(fuseY, fuseX)

        img1X = F.conv2d(img1, flt1, padding=1, groups=1)
        img1Y = F.conv2d(img1, flt2, padding=1, groups=1)
        img1G = torch.sqrt(img1X ** 2 + img1Y ** 2 + 1e-6)  # 添加小值避免除以零
        img1A = torch.atan2(img1Y, img1X)

        img2X = F.conv2d(img2, flt1, padding=1, groups=1)
        img2Y = F.conv2d(img2, flt2, padding=1, groups=1)
        img2G = torch.sqrt(img2X ** 2 + img2Y ** 2 + 1e-6)  # 添加小值避免除以零
        img2A = torch.atan2(img2Y, img2X)

        # 边缘保持估计
        bimap1 = img1G > fuseG
        buffer1 = (img1G == 0) * 1e-6
        img1G = img1G + buffer1
        buffer1 = fuseG / img1G
        buffer2 = img1G / fuseG
        Gaf = bimap1.float() * buffer1 + (1 - bimap1.float()) * buffer2
        Aaf = 1 - torch.abs(fuseA - img1A) * 2 / torch.tensor(math.pi)

        bimap2 = img2G > fuseG
        buffer1 = (img2G == 0) * 1e-6
        img2G = img2G + buffer1
        buffer1 = fuseG / img2G
        buffer2 = img2G / fuseG
        Gbf = bimap2.float() * buffer1 + (1 - bimap2.float()) * buffer2
        Abf = 1 - torch.abs(fuseA - img2A) * 2 / torch.tensor(math.pi)
        # 参数
        gama1 = 0.9994
        gama2 = 0.9879
        k1 = -15
        k2 = -22
        delta1 = 0.5
        delta2 = 0.8

        Qg_AF = gama1 / (1 + torch.exp(k1 * (Gaf - delta1)))
        Qalpha_AF = gama2 / (1 + torch.exp(k2 * (Aaf - delta2)))
        Qaf = Qg_AF * Qalpha_AF

        Qg_BF = gama1 / (1 + torch.exp(k1 * (Gbf - delta1)))
        Qalpha_BF = gama2 / (1 + torch.exp(k2 * (Abf - delta2)))
        Qbf = Qg_BF * Qalpha_BF

        # 计算权重矩阵
        L = 1
        Wa = img1G ** L
        Wb = img2G ** L

        res = (Qaf * Wa + Qbf * Wb).sum() / (Wa + Wb).sum()

        return 1 - res

class MetricXydeas(nn.Module):
    def __init__(self):
        super(MetricXydeas, self).__init__()
    def forward(self,img1,img2,imgf):
        l_g=metricXydeas(img1,img2,imgf )
        return 1-l_g

class Fusionloss(nn.Module):
    def __init__(self):
        super(Fusionloss, self).__init__()
        self.sobelconv = Sobelxy()
        self.mse_criterion = torch.nn.MSELoss()
        self.MetricXydeas=MetricXydeas()
        self.edge_Intensity=edge_Intensity()
        self.Definition=Definition()
    def forward(self, image_vis, image_ir, generate_img):
        image_y = image_vis
        # B, C, W, H = image_vis.shape
        # image_ir = image_ir.expand(B, C, W, H)
        x_in_max = torch.max(image_y, image_ir)
        loss_in = F.l1_loss(generate_img, x_in_max)



        # # Gradient
        y_grad = self.sobelconv(image_y)
        ir_grad = self.sobelconv(image_ir)
        # # B, C, K, W, H = y_grad.shape
        # # ir_grad = ir_grad.expand(B, C, K, W, H)
        generate_img_grad = self.sobelconv(generate_img)
        x_grad_joint = torch.maximum(y_grad, ir_grad)
        loss_grad = F.l1_loss(generate_img_grad, x_grad_joint)

        return loss_in, loss_grad
