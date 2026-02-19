def flat_memory_mb(N, D):
    return (N * D * 4) / (1024 * 1024)

def pq_memory_mb(N, m, nbits):
    return (N * m * (nbits / 8)) / (1024 * 1024)
