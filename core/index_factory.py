import faiss


def build_index(index_type, vectors, nlist=50, m=16, nbits=8):
    d = vectors.shape[1]

    if index_type == "Flat":
        index = faiss.IndexFlatL2(d)
        index.add(vectors)
        return index

    quantizer = faiss.IndexFlatL2(d)

    if index_type == "IVF":
        index = faiss.IndexIVFFlat(quantizer, d, nlist)
        index.train(vectors)
        index.add(vectors)
        return index

    if index_type == "IVFPQ":
        # Validate m divides dimension evenly (FAISS requirement)
        if d % m != 0:
            raise ValueError(
                f"Invalid IVFPQ parameter: m={m} does not divide dimension d={d}. "
                f"For PQ, dimension must be divisible by m (d % m == 0). "
                f"Valid m values for d={d}: {[i for i in range(1, min(d+1, 65)) if d % i == 0]}"
            )

        index = faiss.IndexIVFPQ(quantizer, d, nlist, m, nbits)
        index.train(vectors)
        index.add(vectors)
        return index
