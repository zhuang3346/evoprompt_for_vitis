void prefix_sum(const int in[1024], int out[1024]) {
    int acc = 0;
    for (int i = 0; i < 1024; ++i) {
        acc += in[i];
        out[i] = acc;
    }
}
