from torch import nn, cat, from_numpy
import torch.nn.functional as F

import numpy as _np

class UNet_basic(nn.Module):
    """
    Basic 3D U-Net implementation for single input tensor processing.
    
    This model implements a standard 3D U-Net architecture with encoder-decoder structure,
    skip connections, and batch normalization. It processes a single input tensor and
    produces a single output tensor without complex vector field operations.
    
    Args:
        input_channels_number (int): Number of input channels. Default: 1.
        output_channels_number (int): Number of output channels. Default: 1.
        drop_out_percent (float): Dropout probability for regularization. Default: 0.001.
        layer_channels_number_init (int): Initial number of channels in the first layer. Default: 8.
        conv_kernel_size (tuple): Kernel size for convolutional layers. Default: (3, 3, 3).
        device: Device to run the model on (CPU/GPU). Default: None (auto-detect).
        print_log (bool): Whether to print tensor shapes during forward pass. Default: False.
        final_ReLU (bool): Whether to apply ReLU activation to the final output. Default: True.
    """

    def __init__(self, input_channels_number=1,
                 output_channels_number=1,
                 drop_out_percent=0.001,
                 layer_channels_number_init=8,
                 conv_kernel_size=(3, 3, 3), device=None, print_log=False, final_ReLU=True):
        super(UNet_basic, self).__init__()

        # Channel configuration for each level of the U-Net
        lc = layer_channels_number_init
        layer_channels_number = (lc, int(lc * 2), int(lc * 4))

        # Downsampling convolution parameters
        down_conv_padding = (1, 1, 1)
        down_conv_stride = (2, 2, 2)
        down_conv_kernel_size = (3, 3, 3)

        # Upsampling convolution parameters
        up_conv_padding = ((0, 0, 0), (0, 0, 0))
        up_conv_stride = ((2, 2, 2), (2, 2, 2))
        up_conv_kernel_size = ((2, 2, 2), (2, 2, 2))
        
        self.print_log = print_log

        # Padding for same-size convolutions
        conv_same_padding = (int(conv_kernel_size[0] / 2), 
                           int(conv_kernel_size[2] / 2), 
                           int(conv_kernel_size[2] / 2))

        self.device = device
        
        # Encoder path (contracting)
        self.layer1 = nn.Sequential(
            nn.Conv3d(input_channels_number, layer_channels_number[0], (5, 5, 5), padding=(2, 2, 2)),
            nn.BatchNorm3d(layer_channels_number[0]),
            nn.ReLU(),
        )
        self.layer2 = nn.Sequential(
            nn.Conv3d(layer_channels_number[0], layer_channels_number[0], conv_kernel_size, padding=conv_same_padding),
            nn.BatchNorm3d(layer_channels_number[0]),
            nn.ReLU(),
        )
        self.layer3 = nn.Sequential(
            nn.Conv3d(layer_channels_number[0], layer_channels_number[1], down_conv_kernel_size,
                      stride=down_conv_stride, padding=down_conv_padding),
            nn.BatchNorm3d(layer_channels_number[1]),
        )
        # Feature map size: 27x27x27 at this stage
        self.layer4 = nn.Sequential(
            nn.ReLU(),
        )
        self.layer5 = nn.Sequential(
            nn.Conv3d(layer_channels_number[1], layer_channels_number[1], conv_kernel_size, padding=conv_same_padding),
            nn.BatchNorm3d(layer_channels_number[1]),
            nn.ReLU()
        )
        self.layer6 = nn.Sequential(
            nn.Conv3d(layer_channels_number[1], layer_channels_number[2], down_conv_kernel_size,
                      stride=down_conv_stride, padding=down_conv_padding),
            nn.BatchNorm3d(layer_channels_number[2]),
            nn.ReLU()
        )
        # Feature map size: 14x14x14 at this stage
        self.layer7 = nn.Sequential(
            nn.Conv3d(layer_channels_number[2], layer_channels_number[2], conv_kernel_size, padding=conv_same_padding),
            nn.BatchNorm3d(layer_channels_number[2]),
        )
        self.layer8 = nn.Sequential(
            nn.ReLU()
        )
        
        # Decoder path (expanding)
        self.layer9 = nn.Sequential(
            nn.ConvTranspose3d(layer_channels_number[2], layer_channels_number[1], up_conv_kernel_size[0],
                               stride=up_conv_stride[0], padding=up_conv_padding[0]),
            nn.BatchNorm3d(layer_channels_number[1]),
            nn.ReLU()
        )
        # Feature map size: 27x27x27 at this stage
        self.layer10 = nn.Sequential(
            nn.Conv3d(layer_channels_number[1] * 2, layer_channels_number[1], conv_kernel_size, padding=conv_same_padding),
            nn.BatchNorm3d(layer_channels_number[1]),
        )
        self.layer11 = nn.Sequential(
            nn.ReLU(),
        )
        self.layer12 = nn.Sequential(
            nn.ConvTranspose3d(layer_channels_number[1], layer_channels_number[0], up_conv_kernel_size[1],
                               stride=up_conv_stride[1], padding=up_conv_padding[1]),
            nn.BatchNorm3d(layer_channels_number[0]),
            nn.ReLU()
        )

        # Final output layers
        self.final_layer = nn.Sequential(
            nn.Conv3d(layer_channels_number[0] * 2, layer_channels_number[0], (3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(layer_channels_number[0]),
            nn.ReLU(),
            nn.Conv3d(layer_channels_number[0], layer_channels_number[0], (3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(layer_channels_number[0]),
            nn.ReLU(),
            nn.Conv3d(layer_channels_number[0], layer_channels_number[0], (3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(layer_channels_number[0]),
            nn.ReLU(),
            nn.ConvTranspose3d(layer_channels_number[0], int(layer_channels_number[0]),
                               kernel_size=(1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.Dropout3d(drop_out_percent),
            nn.ConvTranspose3d(int(layer_channels_number[0]), output_channels_number,
                               kernel_size=(1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0)),
        )

        self.final_ReLU = final_ReLU

    def forward(self, input_tensor_1):
        """
        Forward pass through the 3D U-Net architecture.
        
        Implements the standard U-Net encoder-decoder flow with skip connections:
        - Encoder path: Feature extraction with downsampling
        - Decoder path: Feature reconstruction with upsampling
        - Skip connections: Concatenate encoder features with decoder features
        
        Args:
            input_tensor_1 (torch.Tensor): Input tensor of shape (batch, channels, depth, height, width)
            
        Returns:
            torch.Tensor: Output tensor processed through the U-Net architecture
        """
        # Encoder path with downsampling
        down_tensor_1 = self.layer2(self.layer1(input_tensor_1))
        if self.print_log:
            print('down_tensor_1: ', down_tensor_1.shape)
            
        down_tensor_2 = self.layer5(self.layer4(self.layer3(down_tensor_1)))
        if self.print_log:
            print('down_tensor_2: ', down_tensor_2.shape)
            
        down_tensor_3 = self.layer8(self.layer7(self.layer6(down_tensor_2)))
        if self.print_log:
            print('down_tensor_3: ', down_tensor_3.shape)
        
        # Decoder path with upsampling and skip connections
        up_tensor_1 = self.layer9(down_tensor_3)
        if self.print_log:
            print('up_tensor_1: ', up_tensor_1.shape)
            
        # First skip connection
        cat_tensor_1 = cat((up_tensor_1, down_tensor_2), 1)
        up_tensor_2 = self.layer12(self.layer11(self.layer10(cat_tensor_1)))
        if self.print_log:
            print('up_tensor_2: ', up_tensor_2.shape)
            
        # Second skip connection
        cat_tensor_2 = cat((up_tensor_2, down_tensor_1), 1)
        return_tensor = self.final_layer(cat_tensor_2)
        
        # Apply final activation if specified
        if self.final_ReLU:
            return nn.ReLU()(return_tensor)
        else:
            return return_tensor


class UNet(nn.Module):
    """
    Composite U-Net model consisting of multiple basic U-Net modules.
    
    This model runs multiple independent U-Net basic modules in parallel and
    concatenates their outputs. Useful for multi-task learning or generating
    multiple output channels from separate network branches.
    
    Args:
        **kwargs: Keyword arguments passed to UNet_basic constructors.
                  Must include 'output_channels_number' specifying total output channels.
    """

    def __init__(self, **kwargs):
        super(UNet, self).__init__()
        self.netlist = []
        self.model_number = kwargs['output_channels_number']
        
        # Configure each basic U-Net to output 1 channel
        kwargs['output_channels_number'] = 1
        for _ in range(self.model_number):
            self.netlist.append(UNet_basic(**kwargs))

        self.netlist = nn.ModuleList(self.netlist).to(kwargs['device'])

    def forward(self, tensor_input):
        """
        Forward pass through multiple parallel U-Net modules.
        
        Each basic U-Net processes the input independently, and all outputs
        are concatenated along the channel dimension.
        
        Args:
            tensor_input (torch.Tensor): Input tensor to be processed by all U-Net modules
            
        Returns:
            torch.Tensor: Concatenated outputs from all U-Net modules along channel dimension
        """
        tensor_out = []
        for i in range(self.model_number):
            tensor_out.append(self.netlist[i](tensor_input))
        return cat(tensor_out, axis=1)


class UNet_len_angle(nn.Module):
    """
    Dual-output U-Net model for magnitude and angle prediction.
    
    This model combines two separate U-Net branches:
    - One branch predicts magnitude (absolute value) with ReLU activation
    - One branch predicts angle components without final activation
    
    Args:
        **kwargs: Keyword arguments passed to UNet_basic constructors.
    """

    def __init__(self, **kwargs):
        super(UNet_len_angle, self).__init__()
        self.netlist = []
        
        # Magnitude prediction branch (with ReLU for non-negative outputs)
        kwargs['output_channels_number'] = 1
        kwargs['final_ReLU'] = True
        self.abs_model = UNet_basic(**kwargs)
        
        # Angle prediction branch (without final activation for signed outputs)
        kwargs['final_ReLU'] = False
        kwargs['output_channels_number'] = 3
        self.angle_model = UNet_basic(**kwargs)

    def forward(self, tensor_input):
        """
        Forward pass computing both magnitude and angle components.
        
        Args:
            tensor_input (torch.Tensor): Input tensor to both U-Net branches
            
        Returns:
            torch.Tensor: Concatenated tensor containing magnitude (1 channel) 
                         and angle (3 channels) predictions
        """
        return cat([self.abs_model(tensor_input), self.angle_model(tensor_input)], 1)