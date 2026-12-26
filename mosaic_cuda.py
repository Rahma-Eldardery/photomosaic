import numpy as np
from numba import cuda, float32, int32


@cuda.jit
def tileAverageKernel(tiles, tile_avg):
    tile_idx = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    block_size = cuda.blockDim.x
    tile_size = tiles.shape[1]
    pixels = tile_size * tile_size

    r = float32(0.0)
    g = float32(0.0)
    b = float32(0.0)

    for p in range(tid, pixels, block_size):
        y = p // tile_size
        x = p % tile_size
        r += float32(tiles[tile_idx, y, x, 0])
        g += float32(tiles[tile_idx, y, x, 1])
        b += float32(tiles[tile_idx, y, x, 2])

    shared = cuda.shared.array((3, 256), dtype=float32)
    shared[0, tid] = r
    shared[1, tid] = g
    shared[2, tid] = b
    cuda.syncthreads()

    stride = block_size // 2
    while stride > 0:
        if tid < stride:
            shared[0, tid] += shared[0, tid + stride]
            shared[1, tid] += shared[1, tid + stride]
            shared[2, tid] += shared[2, tid + stride]
        cuda.syncthreads()
        stride //= 2

    if tid == 0:
        tile_avg[tile_idx, 0] = shared[0, 0] / pixels
        tile_avg[tile_idx, 1] = shared[1, 0] / pixels
        tile_avg[tile_idx, 2] = shared[2, 0] / pixels


@cuda.jit
def cellAverageKernel(target, cell_avg, cell_size, grid_width):
    cell_idx = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    block_size = cuda.blockDim.x
    total_cells = cell_avg.shape[0]
    if cell_idx >= total_cells:
        return

    cell_row = cell_idx // grid_width
    cell_col = cell_idx % grid_width
    start_y = cell_row * cell_size
    start_x = cell_col * cell_size
    pixels = cell_size * cell_size

    r = float32(0.0)
    g = float32(0.0)
    b = float32(0.0)
    for p in range(tid, pixels, block_size):
        y = start_y + p // cell_size
        x = start_x + p % cell_size
        r += float32(target[y, x, 0])
        g += float32(target[y, x, 1])
        b += float32(target[y, x, 2])

    shared = cuda.shared.array((3, 256), dtype=float32)
    shared[0, tid] = r
    shared[1, tid] = g
    shared[2, tid] = b
    cuda.syncthreads()

    stride = block_size // 2
    while stride > 0:
        if tid < stride:
            shared[0, tid] += shared[0, tid + stride]
            shared[1, tid] += shared[1, tid + stride]
            shared[2, tid] += shared[2, tid + stride]
        cuda.syncthreads()
        stride //= 2

    if tid == 0:
        cell_avg[cell_idx, 0] = shared[0, 0] / pixels
        cell_avg[cell_idx, 1] = shared[1, 0] / pixels
        cell_avg[cell_idx, 2] = shared[2, 0] / pixels


@cuda.jit
def matchKernel(cell_avg, tile_avg, best_tile):
    cell_idx = cuda.grid(1)
    if cell_idx >= cell_avg.shape[0]:
        return

    best_dist = float32(3.4e38)
    best_idx = 0
    for t in range(tile_avg.shape[0]):
        dr = cell_avg[cell_idx, 0] - tile_avg[t, 0]
        dg = cell_avg[cell_idx, 1] - tile_avg[t, 1]
        db = cell_avg[cell_idx, 2] - tile_avg[t, 2]
        dist = dr * dr + dg * dg + db * db
        if dist < best_dist:
            best_dist = dist
            best_idx = t
    best_tile[cell_idx] = best_idx


@cuda.jit
def match_ssd_kernel(target, tiles, best_tile, cell_size, grid_width):
    """One block per cell; threads distribute candidate tiles and reduce best SSD."""
    cell_idx = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    block_size = cuda.blockDim.x
    grid_height = target.shape[0] // cell_size
    if cell_idx >= grid_width * grid_height:
        return

    cell_row = cell_idx // grid_width
    cell_col = cell_idx % grid_width
    num_tiles = tiles.shape[0]

    # Shared reduction buffers; this kernel is launched with 256 threads.
    best_dist = cuda.shared.array(256, dtype=float32)
    best_index = cuda.shared.array(256, dtype=int32)

    local_best = float32(3.4e38)
    local_index = int32(0)

    for t in range(tid, num_tiles, block_size):
        dist = float32(0.0)
        for y in range(cell_size):
            for x in range(cell_size):
                for ch in range(3):
                    diff = float32(target[cell_row * cell_size + y,
                                           cell_col * cell_size + x, ch]) - float32(tiles[t, y, x, ch])
                    dist += diff * diff
        if dist < local_best or (dist == local_best and t < local_index):
            local_best = dist
            local_index = t

    best_dist[tid] = local_best
    best_index[tid] = local_index
    cuda.syncthreads()

    stride = block_size // 2
    while stride > 0:
        if tid < stride:
            other_dist = best_dist[tid + stride]
            other_idx = best_index[tid + stride]
            if other_dist < best_dist[tid] or (
                other_dist == best_dist[tid] and other_idx < best_index[tid]
            ):
                best_dist[tid] = other_dist
                best_index[tid] = other_idx
        cuda.syncthreads()
        stride //= 2

    if tid == 0:
        best_tile[cell_idx] = best_index[0]


@cuda.jit
def assembleKernel(tiles, best_tile, output, cell_size, grid_width):
    x, y = cuda.grid(2)
    height = output.shape[0]
    width = output.shape[1]
    if x < width and y < height:
        cell_row = y // cell_size
        cell_col = x // cell_size
        cell_idx = cell_row * grid_width + cell_col
        tile_idx = best_tile[cell_idx]
        local_y = y % cell_size
        local_x = x % cell_size
        output[y, x, 0] = tiles[tile_idx, local_y, local_x, 0]
        output[y, x, 1] = tiles[tile_idx, local_y, local_x, 1]
        output[y, x, 2] = tiles[tile_idx, local_y, local_x, 2]


def _check_cuda():
    if not cuda.is_available():
        raise RuntimeError("CUDA is not available. Use --mode numpy or configure a supported NVIDIA CUDA environment.")


def tile_averages(tiles, block_size=256):
    _check_cuda()
    if block_size != 256:
        raise ValueError("This reference kernel currently uses a fixed shared buffer for 256 threads.")
    d_tiles = cuda.to_device(np.ascontiguousarray(tiles))
    d_avg = cuda.device_array((tiles.shape[0], 3), dtype=np.float32)
    tileAverageKernel[tiles.shape[0], block_size](d_tiles, d_avg)
    return d_avg.copy_to_host()


def cell_averages(target, cell_size, block_size=256):
    _check_cuda()
    if block_size != 256:
        raise ValueError("This reference kernel currently uses a fixed shared buffer for 256 threads.")
    h, w, _ = target.shape
    grid_w = w // cell_size
    grid_h = h // cell_size
    d_target = cuda.to_device(np.ascontiguousarray(target))
    d_avg = cuda.device_array((grid_h * grid_w, 3), dtype=np.float32)
    cellAverageKernel[grid_h * grid_w, block_size](d_target, d_avg, cell_size, grid_w)
    return d_avg.copy_to_host()


def match_tiles(cell_avg, tile_avg, threads=256):
    _check_cuda()
    d_cells = cuda.to_device(np.ascontiguousarray(cell_avg, dtype=np.float32))
    d_tiles = cuda.to_device(np.ascontiguousarray(tile_avg, dtype=np.float32))
    d_best = cuda.device_array(cell_avg.shape[0], dtype=np.int32)
    blocks = (cell_avg.shape[0] + threads - 1) // threads
    matchKernel[blocks, threads](d_cells, d_tiles, d_best)
    return d_best.copy_to_host()


def match_tiles_ssd(target, tiles, cell_size, threads=256):
    _check_cuda()
    if threads != 256:
        raise ValueError("SSD reference kernel currently uses a fixed shared buffer for 256 threads.")
    d_target = cuda.to_device(np.ascontiguousarray(target))
    d_tiles = cuda.to_device(np.ascontiguousarray(tiles))
    h, w, _ = target.shape
    grid_w = w // cell_size
    grid_h = h // cell_size
    d_best = cuda.device_array(grid_h * grid_w, dtype=np.int32)
    match_ssd_kernel[grid_h * grid_w, threads](
        d_target, d_tiles, d_best, cell_size, grid_w
    )
    return d_best.copy_to_host()


def assemble(tiles, best_tile, grid_w, grid_h):
    _check_cuda()
    size = tiles.shape[1]
    d_tiles = cuda.to_device(np.ascontiguousarray(tiles))
    d_best = cuda.to_device(np.ascontiguousarray(best_tile, dtype=np.int32))
    d_output = cuda.device_array((grid_h * size, grid_w * size, 3), dtype=np.uint8)
    threads = (16, 16)
    blocks = ((grid_w * size + 15) // 16, (grid_h * size + 15) // 16)
    assembleKernel[blocks, threads](d_tiles, d_best, d_output, size, grid_w)
    return d_output.copy_to_host()
