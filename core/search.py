import time

def run_search(index, query_vector, k=5):
    start = time.time()
    D, I = index.search(query_vector, k)
    latency = time.time() - start
    return D, I, latency
