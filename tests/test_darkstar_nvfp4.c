/* Small, model-free oracle for the existing DS4-specific NVFP4 Metal path.
 * Dyadic values make exact FP32 comparison meaningful. Includes global scaling
 * and multi-column verifier/prefill dispatches; no production kernel changes. */
#include "ds4_gpu.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

bool ds4_log_is_tty(FILE *f) { (void)f; return false; }
/* Second matrix deliberately uses a different tensor-wide scale. */
float ds4_nvfp4_global_scale(uint64_t offset) { return offset == 0 ? .125f : .0625f; }
static void check(int ok) { if (!ok) { fputs("NVFP4_TEST_FAILED\n", stderr); exit(2); } }
static const float codebook[16] = {0,.5f,1,1.5f,2,3,4,6,0,-.5f,-1,-1.5f,-2,-3,-4,-6};

static void check_bf16_embedding(uint8_t *map, size_t bytes) {
    enum { D = 263, V = 9, N = 4 };
    const size_t offset = 131072;
    uint16_t *table = (uint16_t *)(map + offset);
    for (int i = 0; i < D*V; i++) table[i] = (uint16_t)(0x3001 + (i % 4096) + ((i & 1) ? 0x8000 : 0));
    int32_t tokens[N] = {V-1, 0, 3, V-1};
    uint32_t result[N*D+16];
    for (int i = 0; i < N*D+16; i++) result[i] = 0xdeadbeef;
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(sizeof(result));
    ds4_gpu_tensor *ids = ds4_gpu_tensor_alloc(sizeof(tokens));
    check(out && ids);
    check(ds4_gpu_tensor_write(out, 0, result, sizeof(result)));
    check(ds4_gpu_tensor_write(ids, 0, tokens, sizeof(tokens)));
    check(ds4_gpu_embed_tokens_quant_tensor(out, ids, map, bytes, offset, 30, V, N, D));
    check(ds4_gpu_synchronize());
    check(ds4_gpu_tensor_read(out, 0, result, sizeof(result)));
    for (int n = 0; n < N; n++) for (int d = 0; d < D; d++)
        check(result[n*D+d] == (uint32_t)table[tokens[n]*D+d] << 16);
    for (int i = N*D; i < N*D+16; i++) check(result[i] == 0xdeadbeef);
    for (int n = 0; n < N; n++) {
        check(ds4_gpu_embed_token_quant_tensor(out, map, bytes, offset, 30, V, tokens[n], D));
        check(ds4_gpu_synchronize());
        check(ds4_gpu_tensor_read(out, 0, result, D*sizeof(uint32_t)));
        for (int d = 0; d < D; d++) check(result[d] == (uint32_t)table[tokens[n]*D+d] << 16);
    }
    check(!ds4_gpu_embed_token_quant_tensor(out, map, bytes, offset, 30, V, V, D));
    check(!ds4_gpu_embed_tokens_quant_tensor(out, ids, map, offset+10, offset, 30, V, N, D));
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(ids);
    puts("BF16 embedding exact oracle PASS: batched, repeated, first/last rows and bounds");
}

int main(void) {
    enum { K = 512, M = 34 };
    const size_t bytes = 1024 * 1024;
    uint8_t *map = mmap(NULL, bytes, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANON, -1, 0);
    check(map != MAP_FAILED);
    check(ds4_gpu_init());
    check(ds4_gpu_set_model_map(map, bytes));
    check_bf16_embedding(map, bytes);
    float weights[M][K];
    for (int m = 0; m < M; m++) {
        for (int b = 0; b < K / 64; b++) {
            uint8_t *p = map + (m * (K/64) + b) * 36;
            for (int s = 0; s < 4; s++) {
                p[32 + s] = (uint8_t)((5 + s) << 3); /* 1/4, 1/2, 1, 2 */
                for (int i = 0; i < 8; i++) {
                    int lo = (m + b + i * 3 + s) % 16;
                    int hi = (m * 3 + b + i * 7 + s * 2) % 16;
                    p[s * 8 + i] = (uint8_t)(lo | (hi << 4));
                    weights[m][b * 64 + s * 16 + i * 2] = codebook[lo] * ldexpf(1, s-2) * .125f;
                    weights[m][b * 64 + s * 16 + i * 2 + 1] = codebook[hi] * ldexpf(1, s-2) * .125f;
                }
            }
        }
    }
    const size_t up_offset = 65536;
    memcpy(map + up_offset, map, M * (K/64) * 36);
    const size_t bf16_offset = 262144;
    uint16_t *bf16 = (uint16_t *)(map + bf16_offset);
    for (int i = 0; i < M*K; i++) {
        float value = ((i * 3) % 31 - 15) / 32.0f;
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        bf16[i] = bits >> 16;
    }
    const int widths[] = {1,2,3,4,5,6,7,8,9,13,15,16,17,31,64};
    for (size_t wi = 0; wi < sizeof(widths)/sizeof(*widths); wi++) {
        int N = widths[wi];
        float *x = malloc(N * K * sizeof(float));
        float *y = malloc((N * M + 16) * sizeof(float));
        check(x && y);
        for (int i = 0; i < N * K; i++) x[i] = ((i * 7) % 17 - 8) / 16.0f;
        for (int i = 0; i < N * M + 16; i++) y[i] = -12345.0f;
        ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc(N * K * sizeof(float));
        ds4_gpu_tensor *ty = ds4_gpu_tensor_alloc((N * M + 16) * sizeof(float));
        check(tx && ty);
        check(ds4_gpu_tensor_write(tx, 0, x, N * K * sizeof(float)));
        check(ds4_gpu_tensor_write(ty, 0, y, (N * M + 16) * sizeof(float)));
        check(ds4_gpu_matmul_quant_tensor(ty, map, bytes, 0, 40, K, M, tx, N));
        check(ds4_gpu_synchronize());
        check(ds4_gpu_tensor_read(ty, 0, y, (N * M + 16) * sizeof(float)));
        for (int n = 0; n < N; n++) for (int m = 0; m < M; m++) {
            double expected = 0;
            for (int k = 0; k < K; k++) expected += (double)weights[m][k] * x[n*K+k];
            if (!isfinite(y[n*M+m]) || y[n*M+m] != (float)expected) {
                fprintf(stderr,"width=%d row=%d token=%d got=%g expected=%g\n",N,m,n,y[n*M+m],expected);
                return 1;
            }
        }
        for (int i = N*M; i < N*M+16; i++) check(y[i] == -12345.0f);
        printf("NVFP4 exact oracle PASS width=%d rows=%d\n", N, M);
        if (N <= 8 && N != 7) {
            check(ds4_gpu_matmul_q4_k_pair_swiglu_rows_tensor(
                ty, map, bytes, 0, up_offset, 40, K, M, tx, N));
            check(ds4_gpu_synchronize());
            float *fused = malloc((N*M+16) * sizeof(float));
            check(fused != NULL);
            check(ds4_gpu_tensor_read(ty, 0, fused, (N*M+16) * sizeof(float)));
            for (int i = 0; i < N*M; i++) {
                float expected = y[i] / (1 + expf(-y[i])) * (y[i] * .5f);
                check(isfinite(fused[i]) && fabsf(fused[i] - expected) <= 2e-6f * fmaxf(1, fabsf(expected)));
            }
            for (int i = N*M; i < N*M+16; i++) check(fused[i] == -12345.0f);
            free(fused);
            printf("NVFP4 fused SwiGLU oracle PASS width=%d rows=%d\n", N, M);
        }
        check(ds4_gpu_matmul_quant_tensor(ty, map, bytes, bf16_offset, 30, K, M, tx, N));
        check(ds4_gpu_synchronize());
        check(ds4_gpu_tensor_read(ty, 0, y, (N*M+16)*sizeof(float)));
        for (int n = 0; n < N; n++) for (int m = 0; m < M; m++) {
            double expected = 0;
            for (int k = 0; k < K; k++) expected += (((m*K+k)*3)%31-15)/32.0 * x[n*K+k];
            check(y[n*M+m] == (float)expected);
        }
        for (int i = N*M; i < N*M+16; i++) check(y[i] == -12345.0f);
        printf("BF16 matrix exact oracle PASS width=%d rows=%d\n", N, M);
        /* Non-dyadic activations exercise real accumulation rounding. The
         * grouped NVFP4 result must equal the original scalar dispatch bits. */
        for (int i = 0; i < N*K; i++) x[i] = sinf(i * .173f) * .71f;
        check(ds4_gpu_tensor_write(tx, 0, x, N*K*sizeof(float)));
        check(ds4_gpu_matmul_quant_tensor(ty, map, bytes, 0, 40, K, M, tx, N));
        check(ds4_gpu_synchronize());
        check(ds4_gpu_tensor_read(ty, 0, y, N*M*sizeof(float)));
        ds4_gpu_tensor *single = ds4_gpu_tensor_alloc(M*sizeof(float));
        check(single != NULL);
        for (int n = 0; n < N; n++) {
            float scalar[M];
            ds4_gpu_tensor *view = ds4_gpu_tensor_view(tx, n*K*sizeof(float), K*sizeof(float));
            check(view != NULL);
            check(ds4_gpu_matmul_quant_tensor(single, map, bytes, 0, 40, K, M, view, 1));
            check(ds4_gpu_synchronize());
            check(ds4_gpu_tensor_read(single, 0, scalar, sizeof(scalar)));
            check(!memcmp(y+n*M, scalar, sizeof(scalar)));
            ds4_gpu_tensor_free(view);
        }
        ds4_gpu_tensor_free(single);
        printf("NVFP4 scalar/grouped bit parity PASS width=%d\n", N);
        ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(ty); free(x); free(y);
    }
    return 0;
}
