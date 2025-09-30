void conv1d(const int x[1024], const int k[3], int y[1024]) {
    // 边界保持
    y[0] = x[0];
    for (int i = 1; i < 1023; ++i) {
        y[i] = k[0] * x[i-1] + k[1] * x[i] + k[2] * x[i+1];
    }
    y[1023] = x[1023];
}
