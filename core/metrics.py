def recall_at_k(I_true, I_test):
    matches = 0
    total = I_true.shape[0] * I_true.shape[1]

    for i in range(I_true.shape[0]):
        matches += len(set(I_true[i]) & set(I_test[i]))

    return matches / total
