void vec_add(const int A[1024], const int B[1024], int C[1024]) {
    for (int i = 0; i < 1024; ++i) {
        C[i] = A[i] + B[i];
    }
}
