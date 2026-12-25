from PIL import Image
import numpy as np

def load_image(path,size):
    img = Image.open(path)
    img = img.resize(size).convert('RGB')
    return np.array(img)




def save_image(path,img):
    img = Image.fromarray(img)
    img.save(path)

arr = load_image('data/targets/cat.png', (1280, 864))
save_image('results/cat_test.png', arr)



if __name__ == '__main__':
    # print(Image.open('data/targets/cat.png').size)
    # print(load_image('data/targets/cat.png',(1280, 864)).shape)


    # arr = load_image('data/targets/cat.png', (1280, 864))
    # print(arr[0][0])

    arr = load_image('data/targets/cat.png', (1280, 864))
    save_image('results/cat_test.png', arr)