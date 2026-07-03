import torch
import numpy as np
import matplotlib.pyplot as plt
from nca_grid import make_seed, to_rgb  # Assuming Phase 1 code is saved as nca_grid.py
from nca_model import CAModel         # Assuming Phase 2 code is saved as nca_model.py

class SimulationEngine:
    def __init__(self, model, grid_size=64, channels=16):
        self.model = model
        self.grid_size = grid_size
        self.channels = channels

    def run_steps(self, state, steps):
        """
        Evolves the state tensor forward by a fixed number of steps.
        This loop is fully differentiable.
        """
        for _ in range(steps):
            state = self.model(state)
        return state

    def generate_trajectory(self, state, total_steps, history_interval=10):
        """
        Runs the simulation and takes 'snapshots' of the grid at regular intervals.
        Excellent for creating animations or multi-panel plots of the growth process.
        """
        history = []
        # Store initial state
        history.append((0, state.clone()))
        
        for step in range(1, total_steps + 1):
            state = self.model(state)
            
            if step % history_interval == 0:
                history.append((step, state.clone()))
                
        return state, history

# --- Verification & Execution ---
if __name__ == "__main__":
    # 1. Setup components
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running simulation on: {device}")
    
    grid_size = 64
    channels = 16
    
    # Initialize our model and seed
    model = CAModel(channel_n=channels).to(device)
    init_state = make_seed(grid_size, channels).to(device)
    
    # Initialize Engine
    engine = SimulationEngine(model, grid_size, channels)
    
    # 2. Run simulation for 80 steps, tracking history every 20 steps
    total_steps = 80
    final_state, history = engine.generate_trajectory(init_state, total_steps, history_interval=20)
    
    # 3. Plot the timeline of growth
    # Note: Because the network weights are initialized to zero, 
    # the image won't change yet! It will look identical across all frames until we train it.
    fig, axes = plt.subplots(1, len(history), figsize=(15, 3))
    for idx, (step, state_snap) in enumerate(history):
        img = to_rgb(state_snap)
        axes[idx].imshow(img)
        axes[idx].set_title(f"Step {step}")
        axes[idx].axis("off")
        
    plt.suptitle("NCA State Over Time (Pre-Training)")
    plt.tight_layout()
    plt.show()