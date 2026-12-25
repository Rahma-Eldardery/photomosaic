import time
import numpy as np
import mosaic_python as mp
import mosaic_numpy as mn
from PIL import Image

def timed(func, *args):
    start = time.perf_counter()
    result = func(*args)
    return result, time.perf_counter() - start

def run(version, target, tiles, cell_size, heavy):
    H, W, _ = target.shape
    times = {}
    if heavy:
        best, times["match"] = timed(version.match_tiles_ssd, target, tiles, cell_size)
    else:
        tile_avg, times["tile_avg"] = timed(version.tile_averages, tiles)
        cell_avg, times["cell_avg"] = timed(version.cell_averages, target, cell_size)
        best, times["match"] = timed(version.match_tiles, cell_avg, tile_avg)
    _, times["assemble"] = timed(version.assemble, tiles, best, W // cell_size, H // cell_size)
    times["total"] = sum(times.values())
    return _, times

def measure(version, target, tiles, cell_size, heavy, repeats=5):
    all_times = []
    for r in range(repeats):
        _, times = run(version, target, tiles, cell_size, heavy)
        all_times.append(times)
    result = {}
    for stage in all_times[0]:
        stage_times = []

        for t in all_times:
            stage_times.append(t[stage])

        result[stage] = float(np.median(stage_times))
    return _, result

if __name__ == "__main__":

    # Create 4 test tiles
    tiles = np.zeros((4, 16, 16, 3), dtype=np.uint8)

    tiles[0][:] = [255, 0, 0]      # Red
    tiles[1][:] = [0, 255, 0]      # Green
    tiles[2][:] = [0, 0, 255]      # Blue
    tiles[3][:] = [255, 255, 0]    # Yellow

    # Create target image
    target = np.zeros((128, 128, 3), dtype=np.uint8)

    colors = [
        [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0],
        [255, 165, 0], [255, 192, 203], [128, 0, 128], [0, 255, 255],
        [255, 255, 255], [0, 0, 0], [128, 128, 128], [255, 0, 255],
        [0, 128, 0], [128, 0, 0], [0, 128, 128], [192, 192, 192]
    ]

    for row in range(8):
        for col in range(8):
            color = colors[(row * 8 + col) % len(colors)]

            y0 = row * 16
            x0 = col * 16

            target[y0:y0+16, x0:x0+16] = color

    target_img = Image.fromarray(target)
    target_img.save("target_timing_cpu.jpg")

    cell_size = 16

    # Test both versions
    for name, version in [("Python", mp), ("NumPy", mn)]:

        print(f"\n===== {name} Version =====")

        out, times = measure(version, target, tiles, cell_size, heavy=False, repeats=5)

        for stage, elapsed in times.items():
            print(f"{stage}: {elapsed:.6f} seconds")

    # Test SSD matching

"""  
    for name, version in [("Python", mp), ("NumPy", mn)]:

        print(f"\n===== {name} Version (SSD) =====")

        out, times = measure(version, target, tiles, cell_size, heavy=True, repeats=5)

        for stage, elapsed in times.items():
            print(f"{stage}: {elapsed:.6f} seconds")

    print("\nAll tests completed successfully!")
"""