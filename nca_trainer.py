import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from PIL import Image

# Import our previous modules
from nca_grid import make_seed, to_rgb
from nca_model import CAModel
from simulation_engine import SimulationEngine

def load_image_target(image_path, size=64):
    """
    Loads an image from your computer, resizes it, and formats it for PyTorch.
    """
    # 1. Open the image file using PIL
    img = Image.open(image_path)
    
    # 2. Resize it to match our Grid Size (e.g., 64x64)
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    
    # 3. Ensure it has 4 channels (Red, Green, Blue, Alpha)
    img = img.convert("RGBA")
    
    # 4. Convert the PIL image into a NumPy array
    # This gives us numbers from 0 to 255
    img_array = np.array(img)
    
    # 5. Convert to a PyTorch Tensor and normalize to 0.0 - 1.0
    # We divide by 255.0 because neural networks like small numbers
    tensor = torch.from_numpy(img_array).float() / 255.0
    
    # 6. PyTorch expects dimensions to be [Channels, Height, Width]
    # Currently it is [Height, Width, Channels], so we rearrange it
    tensor = tensor.permute(2, 0, 1)
    
    return tensor

def train_nca():
    # 1. Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    
    grid_size = 64
    channels = 16
    epochs = 5000  # Number of training iterations
    
    model = CAModel(channel_n=channels).to(device)
    engine = SimulationEngine(model, grid_size, channels)
    
    # The target we want the cells to grow into
    # The target we want the cells to grow into (your custom image)
    target = load_image_target("download.png", grid_size).unsqueeze(0).to(device)
    
    # Optimizer & Loss
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    
    loss_history = []
    
    # 2. Training Loop
    print("Starting Training...")
    progress_bar = tqdm(range(epochs))
    
    for epoch in progress_bar:
        # Start from a fresh seed every time (for basic training)
        state = make_seed(grid_size, channels, batch_size=1).to(device)
        
        # Pick a random number of steps to simulate
        # This forces the NCA to learn to "settle" and maintain the shape
        steps = torch.randint(64, 128, (1,)).item()
        
        # Run the simulation forward
        final_state = engine.run_steps(state, steps)
        
        # Extract the RGBA channels from the final state (first 4 channels)
        predicted_rgba = final_state[:, :4, :, :]
        
        # Calculate loss (Mean Squared Error against the target)
        loss = loss_fn(predicted_rgba, target)
        
        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping is crucial for NCA stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Record keeping
        loss_history.append(loss.item())
        progress_bar.set_postfix({'Loss': f"{loss.item():.4f}"})
        
    print("Training Complete!")
    
    # 3. Visualization of Results
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 3, 1)
    plt.plot(loss_history)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    
    plt.subplot(1, 3, 2)
    plt.imshow(target[0].cpu().permute(1, 2, 0).numpy())
    plt.title("Target Image")
    plt.axis("off")
    
    plt.subplot(1, 3, 3)
    plt.imshow(to_rgb(final_state))
    plt.title("Generated NCA")
    plt.axis("off")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    train_nca()