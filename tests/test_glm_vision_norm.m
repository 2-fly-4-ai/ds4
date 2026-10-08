/* Model-free regression for the vision merger's shared mean/variance scratch.
 * Compile the production kernel, then a scheduling-stress copy that delays one
 * SIMD group before it reads the broadcast mean. Neither changes the math. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void check(bool ok, const char *what) {
    if (!ok) { fprintf(stderr, "VISION_NORM_ERROR %s\n", what); exit(2); }
}

int main(void) { @autoreleasepool {
    NSError *error = nil;
    NSString *body = [NSString stringWithContentsOfFile:@"metal/glm53_vision.metal"
                             encoding:NSUTF8StringEncoding error:&error];
    check(body != nil, "read production source");
    NSString *prefix = @"#include <metal_stdlib>\nusing namespace metal;\n"
        "static inline float glm53_bf16_to_f32(ushort x) { return as_type<float>(uint(x)<<16); }\n";
    NSString *marker = @"const float mean = partial[0];";
    check([body componentsSeparatedByString:marker].count == 2, "unique mean load");
    NSString *delayed = [body stringByReplacingOccurrencesOfString:marker withString:
        @"if (sg == 7u) { device const volatile float *slow = x; "
         "for (uint spin=0; spin<4096u; spin++) { (void)slow[spin]; } }\n"
         "const float mean = ((threadgroup volatile float *)partial)[0];"];
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    check(device && queue, "Metal device/queue");
    enum { WIDTH=4096, ROWS=257, REPEATS=8 };
    const size_t bytes = WIDTH * ROWS * sizeof(float);
    id<MTLBuffer> x = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> y = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> weight = [device newBufferWithLength:WIDTH*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bias = [device newBufferWithLength:WIDTH*2 options:MTLResourceStorageModeShared];
    check(x && y && weight && bias, "buffers");
    float *input = x.contents, *output = y.contents, *reference = malloc(bytes);
    check(reference != NULL, "reference");
    for (int d=0; d<WIDTH; d++) { ((uint16_t *)weight.contents)[d]=0x3f80; ((uint16_t *)bias.contents)[d]=0; }
    for (int r=0; r<ROWS; r++) {
        double sum=0, variance=0;
        for (int d=0; d<WIDTH; d++) {
            float v = 3.0f + (float)((d*17+r*23)%1009)/317.0f;
            input[r*WIDTH+d]=v; sum+=v;
        }
        const double mean=sum/WIDTH;
        for (int d=0; d<WIDTH; d++) { double v=input[r*WIDTH+d]-mean; variance+=v*v; }
        const double inv=1.0/sqrt(variance/WIDTH+1e-5);
        for (int d=0; d<WIDTH; d++) {
            double v=(input[r*WIDTH+d]-mean)*inv;
            reference[r*WIDTH+d]=(float)(0.5*v*(1.0+erf(v/sqrt(2.0))));
        }
    }
    int failures=0;
    for (int stress=0; stress<2; stress++) {
        id<MTLLibrary> library = [device newLibraryWithSource:[prefix stringByAppendingString:stress?delayed:body]
                                                    options:[MTLCompileOptions new] error:&error];
        if (!library) fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);
        check(library != nil, "compile");
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:
            [library newFunctionWithName:@"kernel_glm53_vision_layernorm_gelu"] error:&error];
        check(pipeline != nil, "pipeline");
        unsigned bad=0; float worst=0;
        for (int run=0; run<REPEATS; run++) {
            id<MTLCommandBuffer> cb=[queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
            struct { uint32_t width, rows; float eps; } args={WIDTH,ROWS,1e-5f};
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:weight offset:0 atIndex:2];
            [enc setBuffer:bias offset:0 atIndex:3]; [enc setBuffer:y offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:8*sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(ROWS,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            check(cb.status==MTLCommandBufferStatusCompleted, "GPU command failed");
            for (int i=0; i<WIDTH*ROWS; i++) {
                float diff=fabsf(output[i]-reference[i]);
                if (!isfinite(output[i]) || diff>2e-4f) bad++;
                if (diff>worst) worst=diff;
            }
        }
        printf("VISION_NORM stress=%d rows=%d repeats=%d bad=%u max_error=%g\n",stress,ROWS,REPEATS,bad,worst);
        failures+=bad!=0;
    }
    free(reference);
    return failures?1:0;
} }
