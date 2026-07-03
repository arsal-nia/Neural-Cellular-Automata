import torch
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Configuration ---
GRID_SIZE = 64
CHANNELS = 16  # 4 for RGBA, 12 for hidden features
BATCH_SIZE = 1

# --- 2. Grid Manager ---
def make_seed(size, channels, batch_size=1):
    """
    Initializes a grid of zeros with a single active 'seed' cell in the center.
    Returns a tensor of shape [B, C, H, W].
    """
    # Create an empty, dormant grid
    seed = torch.zeros(batch_size, channels, size, size)
    
    center = size // 2
    
    # Activate the center cell. 
    # We set the Alpha channel (index 3) and all hidden channels to 1.0.
    # RGB remains 0 (black), giving the seed the "energy" it needs to grow.
    seed[:, 3:, center, center] = 1.0 
    
    return seed

# --- 3. Renderer ---
def to_rgb(state_tensor):
    """
    Extracts the RGBA channels from the PyTorch tensor and converts them 
    into a format Matplotlib can render (H, W, 3).
    """
    # Extract the first batch and only the first 4 channels (RGBA)
    rgba = state_tensor[0, :4, :, :].detach().cpu().numpy()
    
    # PyTorch uses [C, H, W], but Matplotlib expects [H, W, C]
    rgba = rgba.transpose(1, 2, 0)
    
    # Isolate RGB and Alpha
    rgb = rgba[:, :, :3]
    alpha = np.clip(rgba[:, :, 3:4], 0, 1)
    
    # Composite the image onto a white background
    img = 1.0 - alpha + rgb * alpha 
    
    return np.clip(img, 0, 1)

# --- 4. Execution ---
if __name__ == "__main__":
    # Create the initial petri dish
    state = make_seed(GRID_SIZE, CHANNELS, BATCH_SIZE)
    
    print(f"Grid Tensor Shape: {state.shape}")
    
    # Visualize the seed
    image_array = to_rgb(state)
    
    plt.figure(figsize=(5, 5))
    plt.imshow(image_array)
    plt.title("NCA Initial State (Seed Cell Active)")
    plt.axis("off")
    plt.show()