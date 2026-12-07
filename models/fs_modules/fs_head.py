import torch
import torch.nn as nn
import torch.nn.functional as F
from models.sr3_modules.se import ChannelSpatialSELayer


device = torch.device("cuda:0" )

def get_in_channels(feat_scales, inner_channel, channel_multiplier):

    in_channels = 0
    for scale in feat_scales:
        if scale < 3:  # 256 x 256
            in_channels += inner_channel * channel_multiplier[0]
        elif scale < 6:  # 128 x 128
            in_channels += inner_channel * channel_multiplier[1]
        elif scale < 9:  # 64 x 64
            in_channels += inner_channel * channel_multiplier[2]
        elif scale < 12:  # 32 x 32
            in_channels += inner_channel * channel_multiplier[3]
        elif scale < 15:  # 16 x 16
            in_channels += inner_channel * channel_multiplier[4]
        else:
            print('Unbounded number for feat_scales. 0<=feat_scales<=14')
    return in_channels


class AttentionBlock(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim_out, 3, padding=1),
            nn.ReLU(),
            ChannelSpatialSELayer(num_channels=dim_out, reduction_ratio=2)
        )

    def forward(self, x):
        return self.block(x)


class Block(nn.Module):
    def __init__(self, dim, dim_out, time_steps):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim * len(time_steps), dim, 1)
            if len(time_steps) > 1
            else None,
            nn.ReLU()
            if len(time_steps) > 1
            else None,
            nn.Conv2d(dim, dim_out, 3, padding=1),
            nn.ReLU()
        )

    def forward(self, x):
        return self.block(x)


class HeadTanh2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1, groups=1):
        super(HeadTanh2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=groups)

    def forward(self, x):
        return torch.tanh(self.conv(x))   # (-1, 1)


class HeadLeakyRelu2d(nn.Module):
    # convolution
    # leaky relu
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1, groups=1):
        super(HeadLeakyRelu2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=groups)

    def forward(self, x):
        return F.leaky_relu(self.conv(x), negative_slope=0.2)


class onvlutioanl(nn.Module):
    def __init__(self,  in_channel, out_channel):
        super(onvlutioanl, self).__init__()
        self.padding=(1,1,1,1)
        self.conv=nn.Conv2d(in_channel,out_channel,kernel_size=3,padding=0,stride=1)
        self.bn=nn.BatchNorm2d(out_channel)
        self.relu=nn.ReLU(inplace=True)

    def forward(self, input):
        out=F.pad(input,self.padding,'replicate')
        out=self.conv(out)
        out=self.bn(out)
        out=self.relu(out)
        return out

class DepthwiseSeparableonv(nn.Module):
    def __init__(self, in_channels):
        super(DepthwiseSeparableonv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        x=x.cuda()
        x = F.relu(self.depthwise(x))
        x = self.pointwise(x)
        return F.relu(x)



class SimpleGate(nn.Module):
    def __init__(self,channel):
        super(SimpleGate, self).__init__()
        self.dconv = DepthwiseSeparableonv(channel)
    def forward(self, x):
        # Assuming x is the output of a convolutional layer with shape (B, C, H, W)
        # Split the channels into two equal parts
        x=x.cuda()
        C = x.shape[1]
        x1, x2 = x[:, :C // 2, :, :], x[:, C // 2:, :, :]

        x1 = self.dconv(x1)
        x2 = self.dconv(x2)

        # SimpleGate: element-wise multiplication
        x = x1 * x2
        return x

class DynamicAttention_MRI(nn.Module):
    def __init__(self, in_channels, out_channel_64=64, out_channel_16=16,out_channel_8=8):
        super(DynamicAttention_MRI, self).__init__()
        self.dconv1 = nn.Conv2d(out_channel_16, out_channel_16, kernel_size=3, padding=1, groups=out_channel_16)
        self.dconv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        self.norm = nn.LayerNorm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channel_16, kernel_size=1)
        self.conv2 = nn.Conv2d(out_channel_8, out_channel_8, kernel_size=1)
        self.conv3=onvlutioanl(out_channel_8, out_channel_16)
        self.SimpleGate=SimpleGate(out_channel_8)
        self.out_onvlutioanl = onvlutioanl(out_channel_16, out_channel_64)
    def forward(self, x):
        # Apply convolution and normalization
        x=x.to(device)
        x0 = self.conv1(x)
        #x1 = self.norm(x1)
        # Apply depthwise convolution and normalization
        x1 = self.dconv1(x0)
        x1 = F.relu(x1)
        # Apply SimpleGate
        x2 = self.SimpleGate(x1)
        # Global Average Pooling
        x_gae = F.adaptive_avg_pool2d(x2, 1)
        # Apply convolution to the global average pooled output
        x_ga = self.conv2(x_gae)
        # Scale the output of global average pooling
        scale = torch.sigmoid(x_ga)
        # Element-wise multiplication with the scaled global average pooled output
        x3 = x2 * scale
        x4=self.conv3(x3)

        out=x4+x0
        out = self.out_onvlutioanl(out)
        return out


class DynamicAttention_SPE(nn.Module):
    def __init__(self, in_channels_SPE, out_channel_16=16, out_channel_64=64,out_channel_8=8):
        super(DynamicAttention_SPE, self).__init__()
        self.dconv1 = nn.Conv2d(out_channel_16, out_channel_16, kernel_size=3, padding=1, groups=out_channel_16)
        self.dconv2 = nn.Conv2d(in_channels_SPE, in_channels_SPE, kernel_size=3, padding=1, groups=in_channels_SPE)
        self.norm = nn.LayerNorm(in_channels_SPE)
        self.conv1 = nn.Conv2d(in_channels_SPE, out_channel_16, kernel_size=1)
        self.conv2 = nn.Conv2d(out_channel_8, out_channel_8, kernel_size=1)
        self.conv3=onvlutioanl(out_channel_8, out_channel_16)
        self.SimpleGate=SimpleGate(out_channel_8)
        self.out_onvlutioanl=onvlutioanl(out_channel_16, out_channel_64)
    def forward(self, x):
        # Apply convolution and normalization
        x=x.to(device)
        x0 = self.conv1(x)
        #x1 = self.norm(x1)
        # Apply depthwise convolution and normalization
        x1 = self.dconv1(x0)
        x1 = F.relu(x1)
        # Apply SimpleGate
        x2 = self.SimpleGate(x1)
        # Global Average Pooling
        x_gae = F.adaptive_avg_pool2d(x2, 1)
        # Apply convolution to the global average pooled output
        x_ga = self.conv2(x_gae)
        # Scale the output of global average pooling
        scale = torch.sigmoid(x_ga)
        # Element-wise multiplication with the scaled global average pooled output
        x3 = x2 * scale
        x4=self.conv3(x3)

        out=x4+x0
        out =self.out_onvlutioanl(out)
        return out


class Inception(nn.Module):
    def __init__(self, in_c, c1=32, c2=64):
        super(Inception, self).__init__()
        # 线路1 1*1的卷积层
        self.p1 = nn.Sequential(
            nn.Conv2d(in_c, c1, kernel_size=1),
            nn.ReLU()
        )
        # 线路2 1*1卷积层后接3*3的卷积
        self.p2 = nn.Sequential(
            nn.Conv2d(in_c, c2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(c2, c1, kernel_size=3, padding=1),
            nn.ReLU()
        )
        # 线路3 1*1卷积层后接5*5的卷积层
        self.p3 = nn.Sequential(
            nn.Conv2d(in_c, c2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(c2, c1, kernel_size=5, padding=2),
            nn.ReLU()
        )
        # 线路4 3*3最大池化后接1*1卷积层
        self.p4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_c, c1, kernel_size=1),
            nn.ReLU()
        )

    def forward(self, x):
        p1 = self.p1(x)
        p2 = self.p2(x)
        p3 = self.p3(x)
        p4 = self.p4(x)
        cat=torch.cat((p1, p2, p3, p4), dim=1)
        out=x+cat
        return out



class Fusion_Head(nn.Module):

    def __init__(self, feat_scales, in_channel=1, in_channels_SPE=1,out_channels=3,channels_128=128, inner_channel=None, channel_multiplier=None, img_size=256,
                 time_steps=None):
        super(Fusion_Head, self).__init__()

        # Define the parameters of the change detection head
        feat_scales.sort(reverse=True)
        self.feat_scales = feat_scales
        self.in_channels = get_in_channels(feat_scales, inner_channel, channel_multiplier)
        self.img_size = img_size
        self.time_steps = time_steps

        # Convolutional layers before parsing to difference head
        self.decoder = nn.ModuleList()
        for i in range(0, len(self.feat_scales)):
            dim = get_in_channels([self.feat_scales[i]], inner_channel, channel_multiplier)

            self.decoder.append(
                Block(dim=dim, dim_out=dim, time_steps=time_steps)
            )

            if i != len(self.feat_scales) - 1:
                dim_out = get_in_channels([self.feat_scales[i + 1]], inner_channel, channel_multiplier)
                self.decoder.append(
                    AttentionBlock(dim=dim, dim_out=dim_out)
                )
        # Final head
        self.rgb_decode2 = HeadLeakyRelu2d(128, 64)
        self.rgb_decode1 = HeadTanh2d(128, 1)
        self.MRI= HeadLeakyRelu2d(1, 64)
        self.SPE = HeadLeakyRelu2d(3, 64)

        self.da_MRI = DynamicAttention_MRI(in_channel)
        self.da_SPE = DynamicAttention_SPE(in_channels_SPE)
        self.Inception=Inception(channels_128)
    def forward(self, feats,data):
        # Decoder
        lvl = 0
        for layer in self.decoder:
            if isinstance(layer, Block):
                f_s = feats[0][self.feat_scales[lvl]]  # feature stacked
                if len(self.time_steps) > 1:
                   for i in range(1, len(self.time_steps)):
                      f_s = torch.cat((f_s, feats[i][self.feat_scales[lvl]]), dim=1)
                   f_s = layer(f_s)
                if lvl != 0:
                    f_s = f_s + x
                lvl += 1
            else:
                f_s = layer(f_s)
                x = F.interpolate(f_s, scale_factor=2, mode="bilinear", align_corners=True)



        image_SPE = data["vis"]
        image_MRI = data["ir"]

        MRI_encoder = self.da_MRI(image_MRI)

        SPE_encoder = self.da_SPE(image_SPE)
        eocoder=torch.cat((MRI_encoder,SPE_encoder),1)
        x_add=x+eocoder
        x = self.Inception(x_add)
        rgb_img = self.rgb_decode1(x)
        return rgb_img