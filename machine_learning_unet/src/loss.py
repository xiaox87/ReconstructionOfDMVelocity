from torch import nn, from_numpy
import torch

class Abs_Len_loss_no_curl(nn.Module):
    """
    Absolute Length Loss without Curl regularization.
    
    This custom loss function combines:
    - Absolute magnitude difference loss (L2 norm)
    - Angular similarity loss (cosine similarity)
    
    The loss is designed for vector field regression tasks where both 
    magnitude and direction accuracy are important.
    """

    def __init__(self, device):
        """
        Initialize the loss module.
        
        Args:
            device (torch.device): Computing device for tensor operations ('cuda' or 'cpu')
        """
        super(Abs_Len_loss_no_curl, self).__init__()
        self.device = device

    def get_abs_len(self, tensor_local):
        """
        Calculate the L2 norm (magnitude) for each spatial position in the tensor.
        
        For an input tensor of shape [batch, 3, height, width, depth],
        computes the magnitude at each (height, width, depth) position.
        
        Args:
            tensor_local (torch.Tensor): Input tensor of shape [batch, 3, height, width, depth]
            
        Returns:
            torch.Tensor: Magnitude tensor of shape [batch, 1, height, width, depth]
        """
        batch_size = tensor_local.shape[0]
        spatial_dims = tensor_local.shape[2:]
        
        # Calculate L2 norm across the vector dimension
        temp_return_tensor = torch.pow(tensor_local, 2)
        temp_return_tensor = torch.sum(temp_return_tensor, dim=1, keepdim=True)  # Sum over vector components
        temp_return_tensor = torch.pow(temp_return_tensor, 0.5)  # Square root for L2 norm
        
        return_tensor = torch.zeros(batch_size, 1, *spatial_dims, device=self.device)
        return_tensor = temp_return_tensor  # Expand to match original spatial dimensions
        
        return return_tensor
    
    def restore(self, data_abs, data_angle):
        """
        Reconstruct vector field from magnitude and normalized direction components.
        
        Args:
            data_abs (torch.Tensor): Magnitude tensor of shape [batch, 1, height, width, depth]
            data_angle (torch.Tensor): Direction tensor of shape [batch, 3, height, width, depth]
            
        Returns:
            torch.Tensor: Reconstructed vector field of shape [batch, 3, height, width, depth]
        """
        # Normalize the direction vectors to unit length
        data_angle_normalized = data_angle / (self.get_abs_len(data_angle) + 1e-8)
        
        # Reconstruct vectors: magnitude * direction
        return_tensor = torch.zeros_like(data_angle_normalized)
        
        for j in range(3):  # Iterate over vector components (x, y, z)
            return_tensor[:, j] = data_abs[:, 0] * data_angle_normalized[:, j]

        return return_tensor

    def forward(self, output, target):
        """
        Compute the combined magnitude and angular loss between prediction and target.
        
        Loss composition:
        - 25% magnitude loss (MSE between L2 norms)
        - 75% angular loss (cosine similarity between direction vectors)
        
        Args:
            output (torch.Tensor): Model prediction tensor of shape [batch, 4, height, width, depth]
                                   where channel 0 is magnitude, channels 1-3 are direction components
            target (torch.Tensor): Ground truth tensor of same shape as output
            
        Returns:
            torch.Tensor: Combined loss value
        """
        # Split tensors into magnitude and direction components
        output_abs, output_angle = output[:, 0:1], output[:, 1:4]  # Magnitude and direction
        target_abs, target_angle = target[:, 0:1], target[:, 1:4]
        
        # Calculate magnitude loss (25% weight)
        magnitude_loss = torch.mean(torch.pow((target_abs - output_abs), 2)) * 0.25
        magnitude_loss = magnitude_loss.to(self.device)
        
        # Calculate angular similarity loss (75% weight)
        angular_loss = torch.tensor(0.0, device=self.device)
        
        # Compute dot product denominator (norms product)
        output_norm = self.get_abs_len(output_angle)
        target_norm = self.get_abs_len(target_angle)
        norm_product = output_norm * target_norm + 1e-5  # Add epsilon for numerical stability
        
        # Calculate cosine similarity for each vector component
        for i in range(3):  # Iterate over x, y, z components
            dot_product = output_angle[:, i] * target_angle[:, i]
            dot_product = dot_product.to(self.device)
            
            # Cosine similarity: dot_product / (||output|| * ||target||)
            cosine_similarity = dot_product / norm_product[:, 0]  # Remove channel dimension
            cosine_similarity = cosine_similarity.to(self.device)
            
            # Angular loss: 1 - cosine_similarity (averaged)
            component_angular_loss = (1.0 / 3.0 - torch.mean(cosine_similarity)) * 0.75
            angular_loss += component_angular_loss
        
        # Combine losses
        total_loss = magnitude_loss + angular_loss
        
        return total_loss