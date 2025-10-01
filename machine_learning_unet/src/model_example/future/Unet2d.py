from torch import nn, cat,from_numpy
import torch.nn.functional as F
import torch

import numpy as _np
class UNet(nn.Module):

    def __init__(self, 
                 input_channels_num=1,
                 output_channels_num=1,
                 drop_out_percent=0.001,
                 layer_channels_number_init=64,
                 conv_kernel_size=(3, 3),device=None):
        """
         only one input linear tensor model,without big vector linear field.
        """
        super(UNet, self).__init__()
        if not device:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        lc=layer_channels_number_init
        layer_channels_number=(lc,int(lc*2),int(lc*4))

        down_conv_padding =(1, 1)
        down_conv_stride = (2, 2)
        down_conv_kernel_size = (3, 3)

        up_conv_padding =((1, 1), (1, 1))
        up_conv_stride = ((2, 2), (2, 2))

        up_conv_kernel_size = ((4,4),(4,4))

        conv_same_padding = (int(conv_kernel_size[0] / 2), int(conv_kernel_size[1] / 2))

        self.device=device
        self.layer1 = nn.Sequential(
            nn.Conv2d(input_channels_num, layer_channels_number[0], (5, 5), padding=(2, 2)
                      ),
            nn.BatchNorm2d(layer_channels_number[0]),
            nn.ReLU(),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(layer_channels_number[0], layer_channels_number[0], conv_kernel_size, padding=conv_same_padding
                      ),
            nn.BatchNorm2d(layer_channels_number[0]),
            nn.ReLU(),
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(layer_channels_number[0], layer_channels_number[1], down_conv_kernel_size,
                      stride=down_conv_stride, padding=down_conv_padding),
            nn.BatchNorm2d(layer_channels_number[1]),
        )
        # 27,27,27
        self.layer4 = nn.Sequential(
            nn.ReLU(),
        )
        self.layer5 = nn.Sequential(
            nn.Conv2d(layer_channels_number[1], layer_channels_number[1], conv_kernel_size, padding=conv_same_padding
                      ),
            nn.BatchNorm2d(layer_channels_number[1]),
            nn.ReLU()
        )
        self.layer6 = nn.Sequential(
            nn.Conv2d(layer_channels_number[1], layer_channels_number[2],
                      down_conv_kernel_size,
                      stride=down_conv_stride, padding=down_conv_padding),
            nn.BatchNorm2d(layer_channels_number[2]),
            nn.ReLU()
        )
        # 14,14,14
        self.layer7 = nn.Sequential(
            nn.Conv2d(layer_channels_number[2], layer_channels_number[2], conv_kernel_size, padding=conv_same_padding
                      ),
            nn.BatchNorm2d(layer_channels_number[2]),
        )
        self.layer8 = nn.Sequential(
            nn.ReLU()
        )
        self.layer9 = nn.Sequential(
            nn.ConvTranspose2d(layer_channels_number[2], layer_channels_number[1], up_conv_kernel_size[0],
                               stride=up_conv_stride[0], padding=up_conv_padding[0]),
            nn.BatchNorm2d(layer_channels_number[1]),
            nn.ReLU()
        )
        # 27,27,27
        self.layer10 = nn.Sequential(
            nn.Conv2d(layer_channels_number[1] * 2, layer_channels_number[1],
                      conv_kernel_size, padding=conv_same_padding
                      ),
            nn.BatchNorm2d(layer_channels_number[1]),
        )
        self.layer11 = nn.Sequential(
            nn.ReLU(),
        )
        self.layer12 = nn.Sequential(
            nn.ConvTranspose2d(layer_channels_number[1], layer_channels_number[0], up_conv_kernel_size[1],
                               stride=up_conv_stride[1], padding=up_conv_padding[1]),
            nn.BatchNorm2d(layer_channels_number[0]),
            nn.ReLU()
        )

        self.final_layer = nn.Sequential(
            nn.Conv2d(layer_channels_number[0] * 2, layer_channels_number[0], (3,3), padding=(1,1)
                      ),
            nn.BatchNorm2d(layer_channels_number[0]),
            nn.ReLU(),
            nn.Conv2d(layer_channels_number[0], layer_channels_number[0], (3,3), padding=(1,1)
                      ),
            nn.BatchNorm2d(layer_channels_number[0]),
            nn.ReLU(),
            nn.Conv2d(layer_channels_number[0], layer_channels_number[0], (3,3), padding=(1,1)
                      ),
            nn.BatchNorm2d(layer_channels_number[0]),
            nn.ReLU(),
            nn.ConvTranspose2d(layer_channels_number[0], int(layer_channels_number[0]),
                               kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.Dropout2d(drop_out_percent),
            nn.ConvTranspose2d(int(layer_channels_number[0]), output_channels_num,
                    kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
        ).to(self.device)
    def forward(self, input_tensor_1):
        
        down_tensor_1 = self.layer2(self.layer1(input_tensor_1))
        #print('down_tensor_1: ',down_tensor_1.shape)
        down_tensor_2 = self.layer5(self.layer4(self.layer3(down_tensor_1)))
        #print('down_tensor_2: ',down_tensor_2.shape)
        down_tensor_3 = self.layer8(self.layer7(self.layer6(down_tensor_2)))
        #print('down_tensor_3: ',down_tensor_3.shape)
        up_tensor_1 = self.layer9(down_tensor_3)
        #print('up_tensor_1: ',up_tensor_1.shape)
        cat_tensor_1 = cat((up_tensor_1, down_tensor_2), 1)
        up_tensor_2 = self.layer12(self.layer11(self.layer10(cat_tensor_1)))
        #print('up_tensor_2: ',up_tensor_2.shape)
        cat_tensor_2 = cat((up_tensor_2, down_tensor_1), 1)
        return_tensor = self.final_layer(cat_tensor_2).to(self.device)
        return return_tensor
    
class UNet_cat(nn.Module):

    def __init__(self,**kwargs):

        super(UNet_cat, self).__init__()
        self.model1=UNet(**kwargs)
        self.model2=UNet(**kwargs)
        self.model3=UNet(**kwargs)
        self.model4=UNet(**kwargs)
        self.model5=UNet(**kwargs)
        self.device=kwargs['device']

    def forward(self,input_tensor_1):

        return torch.cat((self.model1(input_tensor_1),
                          self.model2(input_tensor_1),
                          self.model3(input_tensor_1),
                          self.model4(input_tensor_1),
                          self.model5(input_tensor_1),),
                          axis=1).to(self.device)