import numpy as np
import cv2

class MapEnvironment:
    def __init__(self, map_path: str):
        # load image, convert BGR -> RGB
        self.map_array = cv2.cvtColor(cv2.imread(map_path), cv2.COLOR_BGR2RGB).astype(np.float32)

        self.H, self.W = self.map_array.shape[:2]
        self.s = 50  # 1 world unit = 50 pixels
        self.m = 50  # camera size
        self.margin = self.m / 2 / self.s  # valid boundary margin in world units

        # world bounds derived automatically from image size
        self.x_min = -(self.W / 2) / self.s
        self.x_max =  (self.W / 2) / self.s
        self.y_min = -(self.H / 2) / self.s
        self.y_max =  (self.H / 2) / self.s

    # shift origin from image top left to image center, then scale
    def world_to_pixel(self, x , y):
        col = int(self.W / 2 + x * self.s)
        row = int(self.H / 2 - y * self.s)
        return col, row

    def pixel_to_world(self, col, row):
        x = (col - self.W / 2) / self.s
        y = (self.H / 2 - row) / self.s
        return x, y
    
    def in_bounds(self, x, y):
        return (self.x_min + self.margin <= x <= self.x_max - self.margin and
            self.y_min + self.margin <= y <= self.y_max - self.margin)

    def get_patch(self, x, y):
        # convert world position to pixel centre
        col, row = self.world_to_pixel(x, y)
        half = self.m // 2
        # slice m×m patch centred at (col, row) and limiting to image bounds
        return self.map_array[row - half : row + half,
                              col - half : col + half, :].copy()
    
