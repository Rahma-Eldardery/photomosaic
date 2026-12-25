import pickle
import numpy as np
from PIL import Image


# with open('data/tiles/test_batch', 'rb') as f:
#     data = pickle.load(f, encoding='bytes')


# data = data[b'data']
# print(data.shape)  # (10000, 3072)

# img = data[0].reshape(3, 32, 32).transpose(1, 2, 0)
# Image.fromarray(img).resize((256, 256)).save("results/first.png")

# flat = np.array([255,0,0,255,   0,255,0,255,   0,0,255,255])
# print(flat.shape)
# pages = flat.reshape(3, 2, 2)
# print(pages)
# img = pages.transpose(1, 2, 0)
# print(img)


data = np.array([
    [255,0,0,255,   0,255,0,255,   0,0,255,255],
    [0,255,255,0,   0,255,255,0,   0,255,255,0],
])
print(data.shape)

pages = data.reshape(-1, 3, 2, 2)
print(pages.shape)

imgs = pages.transpose(0, 2, 3, 1)
print(imgs.shape)
print(imgs[0])
print(imgs[1])