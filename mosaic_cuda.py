import numpy as np
from numba import cuda

MAX_BLOCK = 512
BLOCK_SIZE = 256
TILE_CHUNK = 1024
SSD_BATCH = 500


@cuda.jit
def tile_avg_kernel(tiles, out):
    partial = cuda.shared.array((MAX_BLOCK, 3), np.int64)
    tile = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    n = cuda.blockDim.x
    size = tiles.shape[1]
    npix = size * size

    r = 0
    g = 0
    b = 0
    for p in range(tid, npix, n):
        y = p // size
        x = p % size
        r += np.int64(tiles[tile, y, x, 0])
        g += np.int64(tiles[tile, y, x, 1])
        b += np.int64(tiles[tile, y, x, 2])

    partial[tid, 0] = r
    partial[tid, 1] = g
    partial[tid, 2] = b
    cuda.syncthreads()

    stride = 1
    while stride < n:
        if tid % (2 * stride) == 0 and tid + stride < n:
            for c in range(3):
                partial[tid, c] += partial[tid + stride, c]
        cuda.syncthreads()
        stride *= 2

    if tid == 0:
        for c in range(3):
            out[tile, c] = partial[0, c] / npix


@cuda.jit
def cell_avg_kernel(target, size, out):
    partial = cuda.shared.array((MAX_BLOCK, 3), np.int64)
    cell = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    n = cuda.blockDim.x
    grid_w = target.shape[1] // size
    top = (cell // grid_w) * size
    left = (cell % grid_w) * size
    npix = size * size

    r = 0
    g = 0
    b = 0
    for p in range(tid, npix, n):
        y = top + p // size
        x = left + p % size
        r += np.int64(target[y, x, 0])
        g += np.int64(target[y, x, 1])
        b += np.int64(target[y, x, 2])

    partial[tid, 0] = r
    partial[tid, 1] = g
    partial[tid, 2] = b
    cuda.syncthreads()

    stride = 1
    while stride < n:
        if tid % (2 * stride) == 0 and tid + stride < n:
            for c in range(3):
                partial[tid, c] += partial[tid + stride, c]
        cuda.syncthreads()
        stride *= 2

    if tid == 0:
        for c in range(3):
            out[cell, c] = partial[0, c] / npix


@cuda.jit
def match_kernel(cell_avg, tile_avg, best):
    shared_tiles = cuda.shared.array((TILE_CHUNK, 3), np.float32)
    tid = cuda.threadIdx.x
    n = cuda.blockDim.x
    cell = cuda.blockIdx.x * n + tid
    num_cells = cell_avg.shape[0]
    num_tiles = tile_avg.shape[0]

    best_d = np.inf
    best_i = 0

    for start in range(0, num_tiles, TILE_CHUNK):
        count = min(TILE_CHUNK, num_tiles - start)

        for i in range(tid, count, n):
            for c in range(3):
                shared_tiles[i, c] = tile_avg[start + i, c]
        cuda.syncthreads()

        if cell < num_cells:
            for i in range(count):
                dr = np.float64(cell_avg[cell, 0]) - np.float64(shared_tiles[i, 0])
                dg = np.float64(cell_avg[cell, 1]) - np.float64(shared_tiles[i, 1])
                db = np.float64(cell_avg[cell, 2]) - np.float64(shared_tiles[i, 2])
                distance = dr * dr + dg * dg + db * db

                if distance < best_d:
                    best_d = distance
                    best_i = start + i

        cuda.syncthreads()

    if cell < num_cells:
        best[cell] = best_i


@cuda.jit
def match_ssd_kernel(target, tiles, first_cell, best):
    keys = cuda.shared.array(MAX_BLOCK, np.int64)
    cell = first_cell + cuda.blockIdx.x
    tid = cuda.threadIdx.x
    n = cuda.blockDim.x
    num_tiles = tiles.shape[0]
    size = tiles.shape[1]
    grid_w = target.shape[1] // size
    top = (cell // grid_w) * size
    left = (cell % grid_w) * size

    best_key = np.int64(9223372036854775807)

    for t in range(tid, num_tiles, n):
        ssd = np.int64(0)
        for y in range(size):
            for x in range(size):
                for c in range(3):
                    diff = np.int64(target[top + y, left + x, c]) - np.int64(tiles[t, y, x, c])
                    ssd += diff * diff

        key = ssd * np.int64(num_tiles) + np.int64(t)
        if key < best_key:
            best_key = key

    keys[tid] = best_key
    cuda.syncthreads()

    stride = 1
    while stride < n:
        if tid % (2 * stride) == 0 and tid + stride < n:
            if keys[tid + stride] < keys[tid]:
                keys[tid] = keys[tid + stride]
        cuda.syncthreads()
        stride *= 2

    if tid == 0:
        best[cell] = keys[0] % num_tiles


@cuda.jit
def assemble_kernel(tiles, best, grid_w, out):
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    height = out.shape[0]
    width = out.shape[1]

    if i >= height * width:
        return

    y = i // width
    x = i % width
    size = tiles.shape[1]
    tile_index = best[(y // size) * grid_w + x // size]

    for c in range(3):
        out[y, x, c] = tiles[tile_index, y % size, x % size, c]


def _upload(array):
    return cuda.to_device(np.ascontiguousarray(array))


def tile_averages(tiles):
    out = cuda.device_array((len(tiles), 3), np.float32)
    tile_avg_kernel[len(tiles), BLOCK_SIZE](_upload(tiles), out)
    return out.copy_to_host()


def cell_averages(target, cell_size):
    h, w = target.shape[:2]
    cells = (h // cell_size) * (w // cell_size)
    out = cuda.device_array((cells, 3), np.float32)
    cell_avg_kernel[cells, BLOCK_SIZE](_upload(target), cell_size, out)
    return out.copy_to_host()


def match_tiles(cell_avg, tile_avg):
    cells = len(cell_avg)
    best = cuda.device_array(cells, np.int32)
    blocks = (cells + BLOCK_SIZE - 1) // BLOCK_SIZE

    match_kernel[blocks, BLOCK_SIZE](
        _upload(cell_avg.astype(np.float32)),
        _upload(tile_avg.astype(np.float32)),
        best
    )
    return best.copy_to_host()


def match_tiles_ssd(target, tiles, cell_size):
    h, w = target.shape[:2]
    cells = (h // cell_size) * (w // cell_size)
    d_target = _upload(target)
    d_tiles = _upload(tiles)
    best = cuda.device_array(cells, np.int32)

    for first in range(0, cells, SSD_BATCH):
        count = min(SSD_BATCH, cells - first)
        match_ssd_kernel[count, BLOCK_SIZE](d_target, d_tiles, first, best)

    return best.copy_to_host()


def assemble(tiles, best_tile, grid_w, grid_h):
    size = tiles.shape[1]
    height = grid_h * size
    width = grid_w * size
    out = cuda.device_array((height, width, 3), np.uint8)
    blocks = (height * width + BLOCK_SIZE - 1) // BLOCK_SIZE

    assemble_kernel[blocks, BLOCK_SIZE](
        _upload(tiles),
        _upload(best_tile.astype(np.int32)),
        grid_w,
        out
    )
    return out.copy_to_host()
