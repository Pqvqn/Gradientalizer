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
    mapped = np.vectorize(mapping.get)(label)

    # Pick values for the final super-clusters
    cluster_counts = np.unique_counts(label)
    cluster_owners = [-1] * num
    cluster_best = [-1] * num
    for val, ct in zip(cluster_counts.values, cluster_counts.counts):
        supercluster = mapping[val]
        if ct > cluster_best[supercluster]:
            cluster_best[supercluster] = ct
            cluster_owners[supercluster] = val

    supercenter = np.uint8([center[i] for i in cluster_owners])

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
    
