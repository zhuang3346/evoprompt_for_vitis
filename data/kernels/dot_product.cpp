int dot_product(const int A[1024], const int B[1024]) {
    int acc = 0;
    for (int i = 0; i < 1024; ++i) {
        acc += A[i] * B[i];
    }
    return acc;
}
