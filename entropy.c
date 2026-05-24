#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAX_DIM 32
#define EPS 1e-9

static double entropy(const double *p, int n) {
    double h = 0.0;
    for (int i = 0; i < n; i++) {
        if (p[i] > EPS)
            h -= p[i] * log2(p[i]);
    }
    return h;
}

static int read_matrix(const char *path, double m[MAX_DIM][MAX_DIM], int *rows, int *cols) {
    FILE *f = path ? fopen(path, "r") : stdin;
    if (!f) {
        perror(path ? path : "stdin");
        return -1;
    }

    if (fscanf(f, "%d %d", rows, cols) != 2 || *rows <= 0 || *cols <= 0 ||
        *rows > MAX_DIM || *cols > MAX_DIM) {
        fprintf(stderr, "Ожидается: m n, затем m строк по n вероятностей (1 <= m,n <= %d)\n", MAX_DIM);
        if (path) fclose(f);
        return -1;
    }

    double sum = 0.0;
    for (int i = 0; i < *rows; i++) {
        for (int j = 0; j < *cols; j++) {
            if (fscanf(f, "%lf", &m[i][j]) != 1 || m[i][j] < -EPS) {
                fprintf(stderr, "Ошибка чтения p[%d][%d]\n", i + 1, j + 1);
                if (path) fclose(f);
                return -1;
            }
            sum += m[i][j];
        }
    }

    if (path) fclose(f);

    if (fabs(sum - 1.0) > 1e-6) {
        fprintf(stderr, "Предупреждение: сумма вероятностей = %.10f (ожидается 1)\n", sum);
    }
    return 0;
}

static void print_section(const char *title) {
    printf("\n%s\n", title);
    printf("----------------------------------------\n");
}

int main(int argc, char *argv[]) {
    const char *path = (argc == 2) ? argv[1] : NULL;
    if (argc > 2) {
        fprintf(stderr, "Использование: %s [файл_матрицы]\n", argv[0]);
        fprintf(stderr, "Без аргумента матрица читается из stdin.\n");
        fprintf(stderr, "Формат: m n, затем m строк по n чисел p_ij = P(x_i, y_j).\n");
        return 1;
    }

    double joint[MAX_DIM][MAX_DIM];
    int m, n;
    if (read_matrix(path, joint, &m, &n) != 0)
        return 1;

    double px[MAX_DIM] = {0};
    double py[MAX_DIM] = {0};

    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            px[i] += joint[i][j];

    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++)
            py[j] += joint[i][j];

    print_section("Маргинальные распределения");
    printf("P(x_i):\n");
    for (int i = 0; i < m; i++)
        printf("  p(x_%d) = %.6f\n", i + 1, px[i]);
    printf("P(y_j):\n");
    for (int j = 0; j < n; j++)
        printf("  p(y_%d) = %.6f\n", j + 1, py[j]);

    double hx = entropy(px, m);
    double hy = entropy(py, n);

    double h_joint = 0.0;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            if (joint[i][j] > EPS)
                h_joint -= joint[i][j] * log2(joint[i][j]);

    print_section("Энтропии");
    printf("H(X,Y) = %.6f бит\n", h_joint);
    printf("H(X)   = %.6f бит\n", hx);
    printf("H(Y)   = %.6f бит\n", hy);

    print_section("Частные условные энтропии H(X | y_j)");
    double hx_given_y[MAX_DIM] = {0};
    for (int j = 0; j < n; j++) {
        if (py[j] <= EPS) {
            printf("  H(X | y_%d): не определена (p(y_%d) = 0)\n", j + 1, j + 1);
            continue;
        }
        double cond[MAX_DIM];
        for (int i = 0; i < m; i++)
            cond[i] = joint[i][j] / py[j];
        hx_given_y[j] = entropy(cond, m);
        printf("  H(X | y_%d) = %.6f бит\n", j + 1, hx_given_y[j]);
    }

    print_section("Полная условная энтропия H(X | Y)");
    double hx_given_Y = 0.0;
    for (int j = 0; j < n; j++)
        if (py[j] > EPS)
            hx_given_Y += py[j] * hx_given_y[j];
    printf("H(X | Y) = %.6f бит\n", hx_given_Y);

    print_section("Частные условные энтропии H(Y | x_i)");
    double hy_given_x[MAX_DIM] = {0};
    for (int i = 0; i < m; i++) {
        if (px[i] <= EPS) {
            printf("  H(Y | x_%d): не определена (p(x_%d) = 0)\n", i + 1, i + 1);
            continue;
        }
        double cond[MAX_DIM];
        for (int j = 0; j < n; j++)
            cond[j] = joint[i][j] / px[i];
        hy_given_x[i] = entropy(cond, n);
        printf("  H(Y | x_%d) = %.6f бит\n", i + 1, hy_given_x[i]);
    }

    print_section("Полная условная энтропия H(Y | X)");
    double hy_given_X = 0.0;
    for (int i = 0; i < m; i++)
        if (px[i] > EPS)
            hy_given_X += px[i] * hy_given_x[i];
    printf("H(Y | X) = %.6f бит\n", hy_given_X);

    print_section("Взаимная информация");
    printf("I(X;Y) = H(X) - H(X|Y) = %.6f бит\n", hx - hx_given_Y);
    printf("I(X;Y) = H(Y) - H(Y|X) = %.6f бит\n", hy - hy_given_X);

    return 0;
}
