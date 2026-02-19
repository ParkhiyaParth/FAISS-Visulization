from sklearn.decomposition import PCA

def reduce_to_2d(vectors):
    pca = PCA(n_components=2)
    return pca.fit_transform(vectors), pca
