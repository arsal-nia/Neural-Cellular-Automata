import torch
import torch.nn as nn
import torch.nn.functional as F

class CAModel(nn.Module):
    def __init__(self, channel_n=16, fire_rate=0.9):
        super(CAModel, self).__init__()
        self.channel_n = channel_n
        self.fire_rate = fire_rate
        
        # --- The Brain ---
        # Input is 3x the channels (Cell's own state + X gradients + Y gradients)
        # Output is the suggested change for the cell's channels
        self.fc1 = nn.Conv2d(channel_n * 3, 128, 1) # 1x1 Convolution
        self.fc2 = nn.Conv2d(128, 128, 1)     # 1x1 Convolution
        self.fc3 = nn.Conv2d(128, channel_n, 1)     # 1x1 Convolution
        
        # Initialize final layer weights to zero. 
        # This ensures the model doesn't "explode" with noise at the very beginning of training.
        with torch.no_grad():
            self.fc3.weight.zero_()
            self.fc3.bias.zero_()

    def perceive(self, x):
        # --- Perception Filters ---
        # 1. Identity (The cell's own state)
        identity = torch.tensor([[0., 0., 0.], 
                                 [0., 1., 0.], 
                                 [0., 0., 0.]])
        # 2. Sobel X (Horizontal differences)
        dx = torch.tensor([[-1., 0., 1.], 
                           [-2., 0., 2.], 
                           [-1., 0., 1.]]) / 8.0
        # 3. Sobel Y (Vertical differences)
        dy = torch.tensor([[-1., -2., -1.], 
                           [0.,  0.,  0.], 
                           [1.,  2.,  1.]]) / 8.0
        
        # Stack and reshape filters for PyTorch depthwise convolution
        # Shape becomes [3 * channel_n, 1, 3, 3]
        filters = torch.stack([identity, dx, dy]).unsqueeze(1)
        filters = filters.repeat(self.channel_n, 1, 1, 1).to(x.device)
        
        # Apply filters independently to each channel using groups=self.channel_n
        return F.conv2d(x, filters, padding=1, groups=self.channel_n)

    def forward(self, x):
        # 1. Perceive surroundings
        y = self.perceive(x)
        
        # 2. Calculate proposed updates (The Neural Network)
        # Leaky ReLU activation adds non-linearity to the hidden layers
        y = F.leaky_relu(self.fc1(y))
        y = F.leaky_relu(self.fc2(y))
        dx = self.fc3(y)
        
        # 3. Stochastic Update Mask
        # Randomly decide which cells get to update this frame
        update_mask = (torch.rand(x[:, :1, :, :].shape, device=x.device) <= self.fire_rate).float()
        
        # 4. Apply the updates
        x = x + dx * update_mask
        
        # 5. Living Mask
        # A cell is only "alive" if its alpha channel (index 3) is > 0.1.
        # Max pooling ensures cells can only grow adjacent to already living cells.
        alive_mask = (F.max_pool2d(x[:, 3:4, :, :], kernel_size=3, stride=1, padding=1) > 0.1).float()
        x = x * alive_mask
        
        return x