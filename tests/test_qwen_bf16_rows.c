/* Scalar-bit oracle, bounds/tails and microbenchmark for shared BF16 rows. */
#include "ds4_gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
bool ds4_log_is_tty(FILE *f){(void)f;return false;}
static void check(int ok){if(!ok){puts("BF16_ROWS_FAIL");exit(2);}}
static double sec(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(void) {
    setvbuf(stdout,NULL,_IOLBF,0);
    const size_t bytes=128u*1024u*1024u;
    unsigned char *map=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    check(map!=MAP_FAILED&&ds4_gpu_init()&&ds4_gpu_set_model_map(map,bytes));
    const int dims[]={33,257,512,1025,5120};
    const int widths[]={1,2,3,4,5,7,8,9,16,17,32,64};
    for(size_t d=0;d<sizeof(dims)/sizeof(*dims);d++) {
        int k=dims[d],m=d==4?10240:35;
        const size_t offset=4096;uint16_t *w=(uint16_t*)(map+offset);
        for(int i=0;i<k*m;i++){float f=sinf(i*.013f)*.12f;uint32_t bits;memcpy(&bits,&f,4);w[i]=bits>>16;}
        for(size_t n=0;n<sizeof(widths)/sizeof(*widths);n++) {
            int rows=widths[n];size_t xb=(size_t)rows*k*4,yb=(size_t)rows*m*4;
            float *x=malloc(xb),*got=malloc(yb+64),*ref=malloc(m*4);check(x&&got&&ref);
            for(int i=0;i<rows*k;i++)x[i]=cosf(i*.317f)*.71f;
            memset(got,0x5a,yb+64);
            ds4_gpu_tensor *tx=ds4_gpu_tensor_alloc(xb+64),*ty=ds4_gpu_tensor_alloc(yb+64),*one=ds4_gpu_tensor_alloc(m*4);
            check(tx&&ty&&one&&ds4_gpu_tensor_write(tx,32,x,xb)&&ds4_gpu_tensor_write(ty,0,got,yb+64));
            ds4_gpu_tensor *xv=ds4_gpu_tensor_view(tx,32,xb),*yv=ds4_gpu_tensor_view(ty,32,yb);
            check(xv&&yv&&ds4_gpu_qwen_bf16_rows_tensor(yv,map,bytes,offset,k,m,xv,rows));
            check(ds4_gpu_tensor_read(ty,0,got,yb+64));
            for(int j=0;j<8;j++)check(((uint32_t*)got)[j]==0x5a5a5a5a&&((uint32_t*)((char*)got+32+yb))[j]==0x5a5a5a5a);
            for(int r=0;r<rows;r++) {
                ds4_gpu_tensor *v=ds4_gpu_tensor_view(xv,(size_t)r*k*4,k*4);
                check(v&&ds4_gpu_glm53_matmul_bf16(one,map,bytes,offset,k,m,v,1));
                check(ds4_gpu_tensor_read(one,0,ref,m*4));
                if(memcmp((char*)got+32+(size_t)r*m*4,ref,m*4)){printf("mismatch k=%d rows=%d r=%d\n",k,rows,r);return 2;}
                ds4_gpu_tensor_free(v);
            }
            check(!ds4_gpu_qwen_bf16_rows_tensor(yv,map,offset+16,offset,k,m,xv,rows));
            printf("BF16_ROWS_EXACT k=%d m=%d rows=%d tails_bounds_offsets=PASS\n",k,m,rows);
            if(d==4&&rows<=16)for(int pass=0;pass<4;pass++)for(int a=0;a<2;a++) {
                int arm=pass%2?1-a:a;double t=sec();
                check(ds4_gpu_begin_commands());
                for(int it=0;it<10;it++)check(arm?
                    ds4_gpu_qwen_bf16_rows_tensor(yv,map,bytes,offset,k,m,xv,rows):
                    ds4_gpu_glm53_matmul_bf16(yv,map,bytes,offset,k,m,xv,rows));
                check(ds4_gpu_end_commands());
                printf("BF16_ROWS_TIME rows=%d pass=%d arm=%d ms=%.6f\n",rows,pass,arm,(sec()-t)*100);
            }
            ds4_gpu_tensor_free(xv);ds4_gpu_tensor_free(yv);ds4_gpu_tensor_free(tx);ds4_gpu_tensor_free(ty);ds4_gpu_tensor_free(one);free(x);free(got);free(ref);
        }
    }
    puts("BF16_ROWS_PASS");return 0;
}
