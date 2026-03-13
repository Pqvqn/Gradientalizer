import cv2 as cv
import numpy as np
from sklearn.cluster import AgglomerativeClustering
import sys 


def centroids(img, k, num, dist_bias):

    dist_mult = ((img.shape[0] / 2) ** 2 + (img.shape[1] / 2) ** 2) ** 0.5 / dist_bias
    color_mult = 255 / 2

    # Get RGB and x,y for each pixel
    grid = np.indices(img.shape[0:2])
    grid = np.moveaxis(grid, 0, 2)
    
    Z = np.concatenate([img, grid], 2)
    Z = Z.reshape((-1,5))
    Z = np.float32(Z)
    Z[:, :3] /= color_mult
    Z[:, 3:] /= dist_mult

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
        chosen[c, 3:] = avgs[c, 3:]

    #supercenter = np.uint8(chosen)

    chosen[:, :3] *= color_mult
    chosen[:, 3:] *= dist_mult

    # Convert into output image
    outimg = np.uint8(chosen[mapped.flatten()][:, 0:3]).reshape((img.shape))
     
    return np.uint32(chosen), outimg


def draw_gradient(dims, pts):

    z = pts[:, 3:]
    zk = z[:, 0] + 1j * z[:, 1]
    
    m = np.average(z)
    mk = np.average(zk)

    S = np.sqrt(np.sum(np.square(np.subtract(zk, mk))))

    d = np.array([S.real, S.imag])
    d = d / np.linalg.norm(d)

    length = np.dot(z - m, d)
    #proj = m + np.matmul(length[:, None], d[None, :])

    pixels = np.moveaxis(np.indices(dims), 0, 2).reshape((-1, 2))
    pixel_lengths = np.dot(pixels - m, d).reshape(dims)

    plmin = np.min(pixel_lengths)
    plmax = np.max(pixel_lengths)
    pixel_lengths_rep = (pixel_lengths - plmin) / (plmax - plmin)

    gradient_img = np.zeros((dims[0], dims[1], 3))
    sorted = np.argsort(length)
    stops = [None] + [length[x] for x in sorted] + [None]
    colors = [pts[0, :3]] + [pts[x, :3] for x in sorted] + [pts[-1, :3]]

    ranges = [(stops[i], stops[i+1]) for i in range(len(stops) - 1)]
    colorranges = [(colors[i], colors[i+1]) for i in range(len(colors) - 1)]

    for r, c in zip(ranges, colorranges):

        if r[0] is None:
            pixels_scaled = np.ones(pixel_lengths.shape)
        elif r[1] is None:
            pixels_scaled = np.zeros(pixel_lengths.shape)
        else:
            pixels_scaled = (pixel_lengths - r[0]) / (r[1] - r[0])

        #pixels_scaled = np.repeat(pixels_scaled[:, :, None], 3, axis=2)
        #print("pixels_scaled", pixels_scaled.shape)

        pixels_colored = np.matmul(1 - pixels_scaled[:, :, None], c[0][None, :]) + \
                         np.matmul((pixels_scaled[:, :, None]), c[1][None, :])

        if r[0] is None:
            maskL = np.ones(pixel_lengths.shape)
        else:
            maskL = (pixel_lengths >= r[0])
        if r[1] is None:
            maskR = np.ones(pixel_lengths.shape)
        else:
            maskR = (pixel_lengths < r[1])
            
        mask = maskL * maskR
        mask = np.repeat(mask[:, :, None], 3, axis=2)
        pixels_in_range = np.where(mask, pixels_colored, 0)

        gradient_img += pixels_in_range


    return gradient_img / 255


def draw_centroids(img, ctr):

    ctr_pos = ctr[:, 3:]
    for c in ctr_pos:
        img[c[0], c[1], :] = np.array([255, 0, 255])

    return img


def run_filter(img, clusters1, clusters2, dist_weight):
    
    ctrs, regions = centroids(img, clusters1, clusters2, dist_weight)

    #cv.imshow('regions', draw_centroids(regions, ctrs))

    out_img = draw_gradient(img.shape[:-1], ctrs)
    return out_img

if __name__ == "__main__":
    in_img = cv.imread(sys.argv[1])

    out_img = run_filter(in_img, int(sys.argv[2]), int(sys.argv[3]), 20)

    cv.imshow('outimg', out_img)
    cv.waitKey(0)
    cv.destroyAllWindows()
