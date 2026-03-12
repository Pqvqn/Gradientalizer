import cv2 as cv
import numpy as np
from sklearn.cluster import AgglomerativeClustering
import sys 


def centroids(img, k, num):

    # Get RGB and x,y for each pixel
    grid = np.indices(img.shape[0:2])
    grid = np.moveaxis(grid, 0, 2)
    
    Z = np.concatenate([img, grid], 2)
    Z = Z.reshape((-1,5))
    Z = np.float32(Z)

    # Kmeans cluster into a smaller number of color regions
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    ret,label,center=cv.kmeans(Z,k,None,criteria,1,cv.KMEANS_PP_CENTERS)

    # Agglomerative cluster the regions into the actual number of options
    clustering = AgglomerativeClustering(n_clusters=num).fit_predict(center[:, 0:3])
    mapping = {i: c for i, c in enumerate(clustering)}
    revmapping = {c2: [i for i, c1 in enumerate(clustering) if c1 == c2] for c2 in range(num)}
        
    mapped = np.vectorize(mapping.get)(label)

    # Choose region to represent each superregion based on similarity to groupmates
    # and dissimilarity to non-groupmates
    avgs = np.zeros((num, 5))
    for c in revmapping:
        components = center[revmapping[c]]
        avgs[c] = np.average(components, 0)
    chosen = np.zeros((num, 5))
    for c in revmapping:
        diffs = np.square(center[revmapping[c]][:, None, :] - avgs[None, :, :])
        diffs[:, c] *= -1 * (num - 1)
        totaldiffs = np.sum(diffs, 2)
        best = np.argmax(np.sum(totaldiffs, 1))
        chosen[c, :] = center[revmapping[c][best]]

    supercenter = np.uint8(chosen)

    # Convert into output image
    outimg = supercenter[mapped.flatten()][:, 0:3].reshape((img.shape))
     
    cv.imshow('outimg',outimg)
    cv.waitKey(0)
    cv.destroyAllWindows()

    return supercenter


if __name__ == "__main__":
    in_img = cv.imread(sys.argv[1])

    centroids = centroids(in_img, int(sys.argv[2]), int(sys.argv[3]))
    print(centroids)
    
