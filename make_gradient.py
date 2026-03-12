import cv2 as cv
import numpy as np
import sys


def centroids(img, k):

    grid = np.indices(img.shape[0:2])
    grid = np.moveaxis(grid, 0, 2)
    
    Z = np.concatenate([img, grid], 2)
    Z = Z.reshape((-1,5))
    Z = np.float32(Z)
 
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    ret,label,center=cv.kmeans(Z,k,None,criteria,1,cv.KMEANS_PP_CENTERS)
 
    center = np.uint8(center)
    res = center[label.flatten()]
    res2 = res[:, 0:3].reshape((img.shape))
 
    cv.imshow('res2',res2)
    cv.waitKey(0)
    cv.destroyAllWindows()

    return center


if __name__ == "__main__":
    in_img = cv.imread(sys.argv[1])

    centroids = centroids(in_img, int(sys.argv[2]))
    print(centroids)
    
