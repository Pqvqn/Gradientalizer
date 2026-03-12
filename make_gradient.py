import cv2 as cv
import numpy as np
import sys


def centroids(in_img):
    
    Z = img.reshape((-1,3))
 
    Z = np.float32(Z)
 
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    K = 8
    ret,label,center=cv.kmeans(Z,K,None,criteria,10,cv.KMEANS_RANDOM_CENTERS)
 
    center = np.uint8(center)
    res = center[label.flatten()]
    res2 = res.reshape((img.shape))
 
    cv.imshow('res2',res2)
    cv.waitKey(0)
    cv.destroyAllWindows()

    return center


if __name__ == "__main__":
    img = cv.imread(sys.argv[1])

    centroids = centroids(img)
    print(centroids)
    
