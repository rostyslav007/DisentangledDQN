"""
Custom preprocessing for MiniGrid environments.
Converts 64x64 RGB images into classified 7x7 grids with 5 channels.
"""

import torch
import torch.nn.functional as F
import numpy as np

DOORS = [[100.375, 84.4375, 118.625],
         [76, 131.75, 76],
         [122.5625, 81.625, 81.625],
         [131.75, 131.75, 76.0],
         [131.75, 76.0, 76.0],
         [97.5625, 97.5625, 97.5625],
         [76.0, 76.0, 131.75]]

COLORS = {
    "red": np.array([255, 0, 0]),
    "green": np.array([0, 255, 0]),
    "blue": np.array([0, 0, 255]),
    "purple": np.array([112, 39, 195]),
    "yellow": np.array([255, 255, 0]),
    "grey": np.array([100, 100, 100]),
}


def classify_block(block):
    """
    Classify an 8x8 block into one of 6 categories:
    0: unseen, 1: wall, 2: floor, 3: door, 4: goal, 5: open door
    """
    avg_color = block.mean(axis=(0, 1)).tolist()
    if avg_color[0] == avg_color[1] == avg_color[2] == 8.078125:
        return 0  # unseen
    if avg_color[0] == avg_color[1] == avg_color[2] == 146:
        return 1  # wall
    if avg_color[0] == avg_color[1] == avg_color[2] == 81.625:
        return 2  # floor
    if avg_color in DOORS:
        return 3  # door
    if block[4][4].tolist() == COLORS['green'].tolist():
        return 4  # goal
    return 5  # open door


def process_grid(image, block_size=8):
    """
    Process image into classification grid (for reward calculation).
    Returns: numpy array of shape (num_blocks_y, num_blocks_x)
    """
    height, width, channels = image.shape
    num_blocks_y = height // block_size
    num_blocks_x = width // block_size
    classification_grid = np.empty((num_blocks_y, num_blocks_x), dtype=int)

    for i in range(num_blocks_y):
        for j in range(num_blocks_x):
            y_start = i * block_size
            y_end = y_start + block_size
            x_start = j * block_size
            x_end = x_start + block_size
            block = image[y_start:y_end, x_start:x_end, :]
            classification_grid[i, j] = classify_block(block)

    classification_grid[6, 3] = 2  # Hardcoded player position for now
    return classification_grid


def process_image(image, block_size=8):
    """
    Process image into one-hot encoded tensor for neural network input.

    Args:
        image: RGB image of shape (height, width, 3)
        block_size: Size of blocks to classify (default: 8)

    Returns:
        Tensor of shape (5, 7, 7) - one-hot encoded classification grid
        (excludes 'unseen' channel, so 5 channels instead of 6)
    """
    height, width, channels = image.shape
    num_blocks_y = height // block_size
    num_blocks_x = width // block_size
    classification_grid = np.empty((num_blocks_y, num_blocks_x), dtype=int)

    for i in range(num_blocks_y):
        for j in range(num_blocks_x):
            y_start = i * block_size
            y_end = y_start + block_size
            x_start = j * block_size
            x_end = x_start + block_size
            block = image[y_start:y_end, x_start:x_end, :]
            classification_grid[i, j] = classify_block(block)

    classification_grid[6, 3] = 2  # Hardcoded player position for now

    # One-hot encode and remove 'unseen' channel
    one_hot_grid = F.one_hot(torch.tensor(classification_grid), num_classes=6)
    one_hot_grid = one_hot_grid[:, :, 1:]  # Remove first channel (unseen)
    one_hot_grid = one_hot_grid.permute(2, 0, 1).float()  # Convert to float32
    one_hot_grid = one_hot_grid.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    return one_hot_grid
