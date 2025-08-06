import torch.nn as nn
import torch


class DnCNN(nn.Module):
    """
    Denoising Convolutional Neural Network (DnCNN).

    This architecture is based on the original DnCNN model designed for image denoising,
    typically used to learn residual noise which is subtracted from the input image.

    The network consists of:
        - One initial Conv + ReLU layer
        - (num_of_layers - 2) blocks of Conv + BatchNorm + ReLU
        - One final Conv layer (without activation)
    
    Args:
        channels (int): Number of input/output channels (e.g., 1 for grayscale, 3 for RGB). Default is 1.
        num_of_layers (int): Total number of layers in the network. Default is 17.
    """
    def __init__(self, channels=1, num_of_layers=17):
        super(DnCNN, self).__init__()
        kernel_size = 3
        padding = 1
        features = 64
        layers = []
        layers.append(nn.Conv2d(in_channels=channels, out_channels=features, kernel_size=kernel_size, padding=padding, bias=True))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(num_of_layers - 2):
            layers.append(nn.Conv2d(in_channels=features, out_channels=features, kernel_size=kernel_size, padding=padding, bias=False))
            layers.append(nn.BatchNorm2d(features))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(in_channels=features, out_channels=channels, kernel_size=kernel_size, padding=padding, bias=False))
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): Input image tensor of shape (B, C, H, W)

        Returns:
            torch.Tensor: Denoised image (input - predicted noise)
        """
        out = self.dncnn(x)
        return x - out 
    
    def denoise(self,x):
        """
        Denoises a 3-channel image tensor (C, H, W) by applying the network channel-wise.

        Note:
            This method assumes that `x` has shape (3, H, W) and denoises each channel independently.

        Args:
            x (torch.Tensor): Input image tensor with shape (3, H, W)

        Returns:
            torch.Tensor: Denoised image with same shape (3, H, W)
        """
        y = torch.zeros_like(x)
        with torch.no_grad():
            for c in range(3):
                y[c,:,:] = self.forward((x)[c,:,:].unsqueeze(0).unsqueeze(1))
        return y

def load_pretrained_dncnn_model(model_path, channels=1):
    """
    Loads a pretrained DnCNN model from a checkpoint.

    Supports loading from both:
        - state_dict (dictionary of weights)
        - full nn.Module saved with torch.save()

    Args:
        model_path (str): Path to the saved model (.pth or .pt file).
        channels (int): Number of input/output channels. Default is 1.

    Returns:
        DnCNN: The loaded and initialized DnCNN model in evaluation mode, moved to the appropriate device.

    Raises:
        TypeError: If the loaded object is neither a state_dict nor an nn.Module.
    """
    model = DnCNN(channels=channels)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    loaded_obj = torch.load(model_path, map_location=device,weights_only=False)
    
    if isinstance(loaded_obj, dict):
        state_dict = loaded_obj
    elif isinstance(loaded_obj, nn.Module):
        state_dict = loaded_obj.state_dict()
    else:
        raise TypeError(f"Tipo di oggetto non supportato caricato dal percorso '{model_path}': {type(loaded_obj)}")
        
    new_state_dict = {}
    for k, v in state_dict.items(): 
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v 
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict)
    model.eval() 
    return model.to(device) 