void transpose(const int in[64][64], int out[64][64]) {
    for (int i = 0; i < 64; ++i) {
        for (int j = 0; j < 64; ++j) {
            out[j][i] = in[i][j];
        }
    }
}
