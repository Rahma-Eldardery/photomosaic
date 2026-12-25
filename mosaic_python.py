import numpy as np
from PIL import Image

def tile_averages(tiles):
    T, h, w, _ = tiles.shape
    tile_avg = np.zeros((T, 3), dtype=np.float32)
    for t in range(T):
            total0 = 0  #total of R
            total1 = 0  #total of G
            total2 = 0  #total of B
            for y in range(h):
                for x in range(w):
                    total0 += int(tiles[t, y, x, 0])
                    total1 += int(tiles[t, y, x, 1])
                    total2 += int(tiles[t, y, x, 2])
            tile_avg[t, 0] = total0 / (h * w)
            tile_avg[t, 1] = total1 / (h * w)
            tile_avg[t, 2] = total2 / (h * w)
    return tile_avg

def cell_averages(target, cell_size):
    H, W, _ = target.shape
    gh = H // cell_size
    gw = W // cell_size
    cell_avg = np.zeros((gh * gw, 3), dtype=np.float32)
    for row in range(gh):
        for col in range(gw):
            i = row * gw + col
            y0 = row * cell_size
            x0 = col * cell_size
            total0 = 0  #total of R
            total1 = 0  #total of G
            total2 = 0  #total of B
            for y in range(y0, y0 + cell_size):
                for x in range(x0, x0 + cell_size):
                    total0 += int(target[y, x, 0])
                    total1 += int(target[y, x, 1])
                    total2 += int(target[y, x, 2])
            cell_avg[i, 0] = total0 / (cell_size * cell_size)
            cell_avg[i, 1] = total1 / (cell_size * cell_size)
            cell_avg[i, 2] = total2 / (cell_size * cell_size)
    return cell_avg

def match_tiles(cell_avg, tile_avg):
    C = cell_avg.shape[0]
    T = tile_avg.shape[0]
    best_tile = np.zeros(C, dtype=np.int32)
    for i in range(C):
        for t in range(T):
            d = 0.0
            diff0 = float(cell_avg[i, 0]) - float(tile_avg[t, 0])
            diff1 = float(cell_avg[i, 1]) - float(tile_avg[t, 1])
            diff2 = float(cell_avg[i, 2]) - float(tile_avg[t, 2])
            d = diff0 * diff0 + diff1 * diff1  + diff2 * diff2
            if t == 0:
                best_d = d
            else :
                if d < best_d:
                    best_d = d
                    best_tile[i] = t
    return best_tile

def match_tiles_ssd(target, tiles, cell_size):
    H, W, _ = target.shape
    gh = H // cell_size
    gw = W // cell_size
    T = tiles.shape[0]
    best_tile = np.zeros(gh * gw, dtype=np.int32)
    for row in range(gh):
        for col in range(gw):
            i = row * gw + col
            y0 = row * cell_size
            x0 = col * cell_size
            best_d = float("inf")
            for t in range(T):
                d = 0
                for y in range(cell_size):
                    for x in range(cell_size):
                        diff0 = int(target[y0 + y, x0 + x, 0]) - int(tiles[t, y, x, 0])
                        diff1 = int(target[y0 + y, x0 + x, 1]) - int(tiles[t, y, x, 1])
                        diff2 = int(target[y0 + y, x0 + x, 2]) - int(tiles[t, y, x, 2])
                        d += diff0 * diff0 + diff1 * diff1 + diff2 * diff2
                if t == 0:
                    best_d = d
                else :
                    if d < best_d:
                        best_d = d
                        best_tile[i] = t
    return best_tile

def assemble(tiles, best_tile, grid_w, grid_h):
    size = tiles.shape[1]
    final_image = Image.new("RGB", (grid_w * size, grid_h * size))
    for i in range(grid_w * grid_h):
        row = i // grid_w
        col = i % grid_w
        y0 = row * size #size = cell_size = tile_size
        x0 = col * size #size = cell_size = tile_size
        t = best_tile[i]
        tile_array = tiles[t]
        tile_img = Image.fromarray(tile_array)
        final_image.paste(tile_img, (x0, y0))
    final_image.save("photomosaic_python.jpg")
    #final_image.show()

if __name__ == "__main__":

    # Create 4 artificial tiles, each 16x16 pixels
    tiles = np.zeros((4, 16, 16, 3), dtype=np.uint8)

    tiles[0][:] = [255, 0, 0]       # Red
    tiles[1][:] = [0, 255, 0]       # Green
    tiles[2][:] = [0, 0, 255]       # Blue
    tiles[3][:] = [255, 255, 0]     # Yellow

    # Create a target image of size 128x128
    target = np.zeros((128, 128, 3), dtype=np.uint8)

    # More colors for the target
    colors = [
        [255, 0, 0],       # Red
        [0, 255, 0],       # Green
        [0, 0, 255],       # Blue
        [255, 255, 0],     # Yellow
        [255, 165, 0],     # Orange
        [255, 192, 203],   # Pink
        [128, 0, 128],     # Purple
        [0, 255, 255],     # Cyan
        [255, 255, 255],   # White
        [0, 0, 0],         # Black
        [128, 128, 128],   # Gray
        [255, 0, 255],     # Magenta
        [0, 128, 0],       # Dark Green
        [128, 0, 0],       # Maroon
        [0, 128, 128],     # Teal
        [192, 192, 192]    # Silver
    ]

    # Fill the target with different colors
    for row in range(8):
        for col in range(8):
            color = colors[(row * 8 + col) % len(colors)]

            y0 = row * 16
            x0 = col * 16

            target[y0:y0+16, x0:x0+16] = color

    target_img = Image.fromarray(target)

    # Show original target
    target_img.save("target_python.jpg")
    target_img.show()

    cell_size = 16

    # Test tile_averages
    tile_avg = tile_averages(tiles)

    # Test cell_averages
    cell_avg = cell_averages(target, cell_size)

    # Test match_tiles
    best_tile = match_tiles(cell_avg, tile_avg)

    # Test match_tiles_ssd
    best_tile_ssd = match_tiles_ssd(target, tiles, cell_size)

    # Check results
    print("Tile averages shape:", tile_avg.shape)
    print("Cell averages shape:", cell_avg.shape)
    print("Best tiles:", best_tile)
    print("SSD best tiles:", best_tile_ssd)

    # Test assemble
    grid_h = target.shape[0] // cell_size
    grid_w = target.shape[1] // cell_size

    assemble(tiles, best_tile, grid_w, grid_h)

    print("Test completed successfully!")
