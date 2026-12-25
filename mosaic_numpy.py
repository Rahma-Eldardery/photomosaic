import numpy as np
from PIL import Image

def tile_averages(tiles):
    return tiles.mean(axis=(1, 2)).astype(np.float32)

def cell_averages(target, cell_size):
    H, W, _ = target.shape
    gh = H // cell_size
    gw = W // cell_size
    blocks = target.reshape(gh, cell_size, gw, cell_size, 3)
    cells = blocks.transpose(0, 2, 1, 3, 4).reshape(gh * gw, cell_size, cell_size, 3)
    return cells.mean(axis=(1, 2)).astype(np.float32)

def match_tiles(cell_avg, tile_avg):
    C = cell_avg.shape[0]
    best_tile = np.zeros(C, dtype=np.int32)
    for i in range(C):
        cell = cell_avg[i]
        diff = tile_avg - cell
        d = np.sum(diff ** 2, axis=1)
        best_tile[i] = np.argmin(d)
    return best_tile

def match_tiles_ssd(target, tiles, cell_size):
    H, W, _ = target.shape
    gh = H // cell_size
    gw = W // cell_size
    blocks = target.reshape(gh, cell_size, gw, cell_size, 3)
    cells = blocks.transpose(0, 2, 1, 3, 4).reshape(gh * gw, cell_size, cell_size, 3)
    C = cells.shape[0]
    tiles_i = tiles.astype(np.int32)
    best_tile = np.zeros(gh * gw, dtype=np.int32)
    for i in range(C):
            cell = cells[i]
            diff = tiles_i - cell
            squared_differences = diff ** 2
            distances = np.sum(squared_differences, axis=3, keepdims=True)
            tile_distances = np.sum(distances, axis=(1, 2, 3))
            best_tile[i] = np.argmin(tile_distances)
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
    final_image.save("photomosaic_numpy.jpg")
    #final_image.show()

if __name__ == "__main__":

    # Create 4 artificial tiles, each 16x16 pixels
    tiles = np.zeros((4, 16, 16, 3), dtype=np.uint8)

    tiles[0][:] = [255, 0, 0]       # Red
    tiles[1][:] = [0, 255, 0]       # Green
    tiles[2][:] = [0, 0, 255]       # Blue
    tiles[3][:] = [255, 255, 0]     # Yellow

    # Create target image
    target = np.zeros((128, 128, 3), dtype=np.uint8)

    colors = [
        [255, 200, 0],
        [0, 255, 200],
        [200, 0, 255],
        [255, 255, 200],
        [255, 165, 0],
        [255, 192, 203],
        [128, 0, 128],
        [0, 255, 255],
        [255, 255, 255],
        [0, 0, 0],
        [128, 128, 128],
        [255, 0, 255],
        [0, 128, 0],
        [128, 0, 0],
        [0, 128, 128],
        [192, 192, 192]
    ]

    for row in range(8):
        for col in range(8):
            color = colors[(row * 8 + col) % len(colors)]

            y0 = row * 16
            x0 = col * 16

            target[y0:y0+16, x0:x0+16] = color
    
    target_img = Image.fromarray(target)
    
    # Show original target
    target_img.save("target_numpy.jpg")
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

    # Compare results
    print("Tile averages shape:", tile_avg.shape)
    print("Cell averages shape:", cell_avg.shape)

    print("Best tiles (Mean):", best_tile)
    print("Best tiles (SSD):", best_tile_ssd)

    print("Are results equal:", np.array_equal(best_tile, best_tile_ssd))

    # Assemble final image using Mean matching
    grid_h = target.shape[0] // cell_size
    grid_w = target.shape[1] // cell_size

    assemble(tiles, best_tile, grid_w, grid_h)

    # Show original target
    target_img = Image.fromarray(target)
    target_img.show()

    print("Test completed successfully!")