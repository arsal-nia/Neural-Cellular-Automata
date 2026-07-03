import cv2
import torch
import numpy as np

# Import our previous modules
from nca_grid import make_seed
from nca_model import CAModel

class NCAVisualizer:
    def __init__(self, model, grid_size=64, channels=16):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.grid_size = grid_size
        self.channels = channels
        
        # Initialize the world
        self.state = make_seed(self.grid_size, self.channels).to(self.device)
        self.drawing = False
        self.brush_size = 4

    def damage_grid(self, x, y):
        """Erases all cells within the brush radius by setting them to 0."""
        # OpenCV coordinates are (x, y), PyTorch is (y, x)
        y_min = max(0, y - self.brush_size)
        y_max = min(self.grid_size, y + self.brush_size)
        x_min = max(0, x - self.brush_size)
        x_max = min(self.grid_size, x + self.brush_size)
        
        # Zero out all channels (RGBA and Hidden Memory) in this area
        self.state[:, :, y_min:y_max, x_min:x_max] = 0.0

    def mouse_callback(self, event, x, y, flags, param):
        """Handles mouse interactions with the OpenCV window."""
        # Scale coordinates because we will upscale the window for visibility
        scale = 8  
        grid_x, grid_y = x // scale, y // scale

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.damage_grid(grid_x, grid_y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.damage_grid(grid_x, grid_y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False

    def get_render_image(self):
        """Converts the tensor to a viewable OpenCV image (BGR format)."""
        # Extract RGBA
        rgba = self.state[0, :4, :, :].detach().cpu().numpy().transpose(1, 2, 0)
        rgb = rgba[:, :, :3]
        alpha = np.clip(rgba[:, :, 3:4], 0, 1)
        
        # Composite on white background
        img = 1.0 - alpha + rgb * alpha
        img = np.clip(img, 0, 1)
        
        # OpenCV expects BGR colors, not RGB, so we flip the color channels
        img_bgr = img[:, :, ::-1] 
        return img_bgr

    def run(self):
        """Starts the interactive real-time simulation loop."""
        window_name = "Neural Cellular Automata - Interactive"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, self.mouse_callback)
        
        # Resize window so it's not a tiny 64x64 square on your monitor
        cv2.resizeWindow(window_name, self.grid_size * 8, self.grid_size * 8)
        
        print("--- Controls ---")
        print("Click & Drag : Erase/Damage cells")
        print("R            : Reset the grid to a single seed")
        print("Q or ESC     : Quit simulation")

        paused = False

        while True:
            if not paused:
                # Evolve the state one step forward
                with torch.no_grad():
                    self.state = self.model(self.state)

            # Render
            img = self.get_render_image()
            cv2.imshow(window_name, img)

            # Handle Keyboard Input
            key = cv2.waitKey(10) & 0xFF
            if key == 27 or key == ord('q'):  # ESC or Q to quit
                break
            elif key == ord('r'):             # R to reset
                self.state = make_seed(self.grid_size, self.channels).to(self.device)
            elif key == ord(' '):             # Space to pause
                paused = not paused

        cv2.destroyAllWindows()

# --- Execution ---
if __name__ == "__main__":
    # In a complete project, you would load your trained weights here:
    # model = CAModel(channel_n=16)
    # model.load_state_dict(torch.load("trained_nca_model.pth"))
    
    # For now, we will just load an untrained model to test the interface
    model = CAModel(channel_n=16)
    model.eval()  # Set to evaluation mode
    
    app = NCAVisualizer(model)
    app.run()