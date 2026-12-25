import pickle
import numpy as np
from PIL import Image

def load_tiles(folder,n):
  tiles = []
  for i in range(1,6):
    with open(f'{folder}/data_batch_{i}', 'rb') as f:
      data = pickle.load(f, encoding='bytes')
    tiles.append(data[b'data'])
    total = sum([len(t) for t in tiles])
    if total >= n:
        break

  tiles = np.concatenate(tiles)

  return tiles[:n].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)



print(load_tiles('data/tiles', 15000).shape)