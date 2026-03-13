import cv2 as cv
import numpy as np
import sys

import make_gradient


def grid_filter(image, filter, box_size):

    boxes = split_image(image.shape[:2], box_size)
    new_img = np.zeros(image.shape)
    i = 0
    for x in range(boxes.shape[0] - 1):
        for y in range(boxes.shape[1] - 1):
            bounds = (boxes[x, y], boxes[x+1, y+1])
            boxinimg = image[bounds[0][0]:bounds[1][0], bounds[0][1]:bounds[1][1], :]

            if boxinimg.shape[0] * boxinimg.shape[1] > 0:         
                boxoutimg = filter(boxinimg)
                new_img[bounds[0][0]:bounds[1][0], bounds[0][1]:bounds[1][1], :] = boxoutimg

            i += 1
            print(f"{i} / {(boxes.shape[0]-1) * (boxes.shape[1]-1)}")

    return new_img

def split_image(dims, box_size):

    num_boxes = dims // box_size
    margin = (dims % box_size) / 2

    diff = np.zeros((num_boxes[1] + 3, num_boxes[0] + 3, 2))
    diff[2:-1, :, 1] = box_size[1]
    diff[:, 2:-1, 0] = box_size[0]
    diff[1, :, 1] = margin[1]
    diff[-1, :, 1] = margin[1]
    diff[:, 1, 0] = margin[0]
    diff[:, -1, 0] = margin[0]
    
    cumu = np.empty(diff.shape)
    cumu[:, :, 0] = np.cumsum(diff[:, :, 0], axis=1)
    cumu[:, :, 1] = np.cumsum(diff[:, :, 1], axis=0)

    cumu = np.uint16(cumu)

    return cumu
    


if __name__ == "__main__":
    in_img = cv.imread(sys.argv[1])
    square = np.array((int(sys.argv[2]), int(sys.argv[2])))
    grad_filter = lambda x: make_gradient.run_filter(x, 20, 3, 20)

    out_img = grid_filter(in_img, grad_filter, square)

    cv.imshow('outimg', out_img)
    cv.waitKey(0)
    cv.destroyAllWindows()
    
