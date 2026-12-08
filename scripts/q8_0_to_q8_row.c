/* Convert Q8_0 routed MoE expert tensors (blk.*.ffn_{gate,up,down}_exps.weight)
 * in a GGUF file to native planar DS4_TENSOR_Q8_ROW (type 102):
 *   [total_rows * cols] int8_t  followed by  [total_rows] float32 per-row scales.
 * All metadata and non-expert tensors are copied byte-for-byte verbatim. */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define DS4_TENSOR_Q8_0   8u
#define DS4_TENSOR_Q8_ROW 102u

typedef struct {
    char    *name;
    uint32_t ndim;
    uint64_t dims[4];
    uint64_t elements;
    uint32_t src_type;
    uint32_t dst_type;
    uint64_t src_rel_off;
    uint64_t dst_rel_off;
    uint64_t src_bytes;
    uint64_t dst_bytes;
    int      convert;
} tensor_rec;

static uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1u) / a * a;
}

static uint16_t rd_u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static uint32_t rd_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd_u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

static float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint64_t gguf_skip_val(const uint8_t *mm, uint64_t off, uint32_t vt) {
    switch (vt) {
    case 0: case 1: case 7: return off + 1;
    case 2: case 3: return off + 2;
    case 4: case 5: case 6: return off + 4;
    case 10: case 11: case 12: return off + 8;
    case 8: { uint64_t l = rd_u64(mm + off); return off + 8 + l; }
    case 9: {
        uint32_t et = rd_u32(mm + off);
        uint64_t cnt = rd_u64(mm + off + 4);
        off += 12;
        for (uint64_t i = 0; i < cnt; i++) off = gguf_skip_val(mm, off, et);
        return off;
    }
    default:
        fprintf(stderr, "unsupported gguf kv type %u\n", vt);
        exit(1);
    }
}

static uint64_t type_nbytes(uint32_t t, uint64_t elems) {
    uint64_t be = 1, bb = 1;
    switch (t) {
    case 0:  be = 1;   bb = 4;   break; /* F32 */
    case 1:  be = 1;   bb = 2;   break; /* F16 */
    case 2:  be = 32;  bb = 18;  break; /* Q4_0 */
    case 3:  be = 32;  bb = 20;  break; /* Q4_1 */
    case 8:  be = 32;  bb = 34;  break; /* Q8_0 */
    case 10: be = 256; bb = 84;  break; /* Q2_K */
    case 12: be = 256; bb = 144; break; /* Q4_K */
    case 13: be = 256; bb = 176; break; /* Q5_K */
    case 14: be = 256; bb = 210; break; /* Q6_K */
    case 15: be = 256; bb = 292; break; /* Q8_K */
    case 16: be = 256; bb = 66;  break; /* IQ2_XXS */
    case 24: be = 1;   bb = 1;   break; /* I8 */
    case 26: be = 1;   bb = 4;   break; /* I32 */
    case 30: be = 1;   bb = 2;   break; /* BF16 */
    case 39: be = 32;  bb = 17;  break; /* MXFP4 */
    default:
        fprintf(stderr, "unsupported gguf tensor type %u\n", t);
        exit(1);
    }
    return ((elems + be - 1u) / be) * bb;
}

static int ends_with(const char *s, const char *suf) {
    size_t sl = strlen(s), sufl = strlen(suf);
    return sl >= sufl && strcmp(s + sl - sufl, suf) == 0;
}

static int write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n > (64u << 20) ? (64u << 20) : n);
        if (w <= 0) {
            if (errno == EINTR) continue;
            perror("write");
            return -1;
        }
        p += (size_t)w;
        n -= (size_t)w;
    }
    return 0;
}

static int write_zeros(int fd, size_t n) {
    static const uint8_t zeros[4096] = {0};
    while (n > 0) {
        size_t chunk = n > sizeof(zeros) ? sizeof(zeros) : n;
        if (write_all(fd, zeros, chunk) != 0) return -1;
        n -= chunk;
    }
    return 0;
}

typedef struct {
    const uint8_t *src;
    int8_t        *dst_q;
    float         *dst_sc;
    uint64_t       row_start;
    uint64_t       row_end;
    uint64_t       cols;
} conv_job;

static void *conv_worker(void *arg) {
    const conv_job *j = (const conv_job *)arg;
    const uint64_t cols = j->cols;
    const uint64_t nb = cols / 32u;
    const uint64_t src_rb = nb * 34u;
    for (uint64_t r = j->row_start; r < j->row_end; r++) {
        const uint8_t *rb = j->src + r * src_rb;
        float rmax = 0.0f;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = rb + b * 34u;
            const float d = fabsf(fp16_to_f32(rd_u16(blk)));
            const int8_t *qs = (const int8_t *)(blk + 2);
            int mq = 0;
            for (int i = 0; i < 32; i++) {
                int a = qs[i] < 0 ? -qs[i] : qs[i];
                if (a > mq) mq = a;
            }
            const float bm = d * (float)mq;
            if (bm > rmax) rmax = bm;
        }
        const float sc = rmax > 0.0f ? (rmax / 127.0f) : 0.0f;
        const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
        j->dst_sc[r] = sc;
        int8_t *out = j->dst_q + r * cols;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = rb + b * 34u;
            const float ratio = fp16_to_f32(rd_u16(blk)) * inv;
            const int8_t *qs = (const int8_t *)(blk + 2);
            int8_t *ob = out + b * 32u;
            for (int i = 0; i < 32; i++) {
                float v = rintf((float)qs[i] * ratio);
                if (v < -127.0f) v = -127.0f;
                if (v >  127.0f) v =  127.0f;
                ob[i] = (int8_t)v;
            }
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s input.gguf output.gguf\n", argv[0]);
        return 1;
    }
    int ifd = open(argv[1], O_RDONLY);
    if (ifd < 0) { perror("open input"); return 1; }
    struct stat st;
    if (fstat(ifd, &st) != 0) { perror("fstat"); return 1; }
    const uint64_t fsize = (uint64_t)st.st_size;
    const uint8_t *mm = (const uint8_t *)mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, ifd, 0);
    if (mm == MAP_FAILED) { perror("mmap"); return 1; }

    if (fsize < 24 || memcmp(mm, "GGUF", 4) != 0) {
        fprintf(stderr, "not a GGUF file\n");
        return 1;
    }
    const uint64_t n_tensors = rd_u64(mm + 8);
    const uint64_t n_kv = rd_u64(mm + 16);
    uint64_t off = 24;
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        const uint64_t kl = rd_u64(mm + off); off += 8;
        const char *kp = (const char *)(mm + off); off += kl;
        const uint32_t vt = rd_u32(mm + off); off += 4;
        if (kl == 17 && memcmp(kp, "general.alignment", 17) == 0 && vt == 4) {
            alignment = rd_u32(mm + off);
        }
        off = gguf_skip_val(mm, off, vt);
    }
    const uint64_t kv_end = off;

    tensor_rec *recs = (tensor_rec *)calloc(n_tensors, sizeof(*recs));
    uint64_t dst_rel = 0;
    uint64_t n_conv = 0;
    for (uint64_t i = 0; i < n_tensors; i++) {
        tensor_rec *r = &recs[i];
        const uint64_t nl = rd_u64(mm + off); off += 8;
        r->name = (char *)malloc(nl + 1);
        memcpy(r->name, mm + off, nl);
        r->name[nl] = '\0';
        off += nl;
        r->ndim = rd_u32(mm + off); off += 4;
        r->elements = 1;
        for (uint32_t d = 0; d < r->ndim; d++) {
            r->dims[d] = rd_u64(mm + off); off += 8;
            r->elements *= r->dims[d];
        }
        r->src_type = rd_u32(mm + off); off += 4;
        r->src_rel_off = rd_u64(mm + off); off += 8;
        r->src_bytes = type_nbytes(r->src_type, r->elements);
        r->convert = (r->src_type == DS4_TENSOR_Q8_0 && r->ndim == 3 &&
                      (r->dims[0] % 32u) == 0 &&
                      (ends_with(r->name, ".ffn_gate_exps.weight") ||
                       ends_with(r->name, ".ffn_up_exps.weight") ||
                       ends_with(r->name, ".ffn_down_exps.weight")));
        if (r->convert) {
            const uint64_t n_rows = r->elements / r->dims[0];
            r->dst_type = DS4_TENSOR_Q8_ROW;
            r->dst_bytes = n_rows * (r->dims[0] + 4u);
            n_conv++;
        } else {
            r->dst_type = r->src_type;
            r->dst_bytes = r->src_bytes;
        }
        dst_rel = align_up(dst_rel, alignment);
        r->dst_rel_off = dst_rel;
        dst_rel += r->dst_bytes;
    }
    const uint64_t src_data_pos = align_up(off, alignment);
    const uint64_t dst_data_pos = align_up(off, alignment);
    fprintf(stderr, "Converting %llu/%llu routed MoE tensors to native Q8_ROW (alignment=%llu)\n",
            (unsigned long long)n_conv, (unsigned long long)n_tensors, (unsigned long long)alignment);

    int ofd = open(argv[2], O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (ofd < 0) { perror("open output"); return 1; }

    /* Write header + KV verbatim */
    if (write_all(ofd, mm, kv_end) != 0) return 1;

    /* Write updated tensor info table */
    uint64_t cur = kv_end;
    for (uint64_t i = 0; i < n_tensors; i++) {
        const tensor_rec *r = &recs[i];
        const uint64_t nl = strlen(r->name);
        if (write_all(ofd, &nl, 8) != 0 ||
            write_all(ofd, r->name, nl) != 0 ||
            write_all(ofd, &r->ndim, 4) != 0 ||
            write_all(ofd, r->dims, r->ndim * 8u) != 0 ||
            write_all(ofd, &r->dst_type, 4) != 0 ||
            write_all(ofd, &r->dst_rel_off, 8) != 0) return 1;
        cur += 8 + nl + 4 + r->ndim * 8u + 4 + 8;
    }
    if (cur != off) { fprintf(stderr, "header size mismatch\n"); return 1; }
    if (write_zeros(ofd, dst_data_pos - cur) != 0) return 1;

    /* Allocate reusable scratch buffer for converted MoE tensors */
    uint64_t max_dst = 0;
    for (uint64_t i = 0; i < n_tensors; i++) {
        if (recs[i].convert && recs[i].dst_bytes > max_dst) max_dst = recs[i].dst_bytes;
    }
    uint8_t *scratch = max_dst ? (uint8_t *)malloc(max_dst) : NULL;

    uint64_t written_rel = 0;
    uint64_t done_conv = 0;
    const int n_threads = 10;
    for (uint64_t i = 0; i < n_tensors; i++) {
        const tensor_rec *r = &recs[i];
        if (r->dst_rel_off > written_rel) {
            if (write_zeros(ofd, r->dst_rel_off - written_rel) != 0) return 1;
            written_rel = r->dst_rel_off;
        }
        const uint8_t *src_ptr = mm + src_data_pos + r->src_rel_off;
        if (!r->convert) {
            if (write_all(ofd, src_ptr, r->src_bytes) != 0) return 1;
        } else {
            const uint64_t cols = r->dims[0];
            const uint64_t n_rows = r->elements / cols;
            int8_t *dst_q = (int8_t *)scratch;
            float  *dst_sc = (float *)(scratch + n_rows * cols);
            pthread_t th[10];
            conv_job jobs[10];
            for (int t = 0; t < n_threads; t++) {
                jobs[t].src = src_ptr;
                jobs[t].dst_q = dst_q;
                jobs[t].dst_sc = dst_sc;
                jobs[t].row_start = (n_rows * (uint64_t)t) / (uint64_t)n_threads;
                jobs[t].row_end   = (n_rows * (uint64_t)(t + 1)) / (uint64_t)n_threads;
                jobs[t].cols = cols;
                pthread_create(&th[t], NULL, conv_worker, &jobs[t]);
            }
            for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);
            if (write_all(ofd, scratch, r->dst_bytes) != 0) return 1;
            done_conv++;
            if (done_conv % 20 == 0 || done_conv == n_conv) {
                fprintf(stderr, "  converted %llu/%llu MoE tensors\n",
                        (unsigned long long)done_conv, (unsigned long long)n_conv);
            }
        }
        written_rel += r->dst_bytes;
    }

    free(scratch);
    for (uint64_t i = 0; i < n_tensors; i++) free(recs[i].name);
    free(recs);
    close(ofd);
    munmap((void *)mm, fsize);
    close(ifd);
    fprintf(stderr, "Done! Output size: %.2f GiB (was %.2f GiB, saved %.2f GiB)\n",
            (double)(dst_data_pos + written_rel) / 1073741824.0,
            (double)fsize / 1073741824.0,
            (double)((int64_t)fsize - (int64_t)(dst_data_pos + written_rel)) / 1073741824.0);
    return 0;
}
