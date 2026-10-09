/* Model-free exact scheduling regression and reversed-order GPU benchmark.
 * One SIMD group is the previous production query mapping. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(bool ok, const char *what) {
    if (!ok) { fprintf(stderr,"VISION_ATTENTION_ERROR %s\n",what); exit(2); }
}
int main(void) { @autoreleasepool {
    NSError *error=nil;
    NSString *body=[NSString stringWithContentsOfFile:@"metal/glm53_vision.metal" encoding:NSUTF8StringEncoding error:&error];
    check(body!=nil,"source");
    NSString *prefix=@"#include <metal_stdlib>\nusing namespace metal;\nstatic inline float glm53_bf16_to_f32(ushort x) { return as_type<float>(uint(x)<<16); }\n";
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[device newCommandQueue];
    id<MTLLibrary> library=[device newLibraryWithSource:[prefix stringByAppendingString:body] options:[MTLCompileOptions new] error:&error];
    if(!library) fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);
    check(library!=nil,"compile");
    id<MTLComputePipelineState> pipeline=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"kernel_glm53_vision_attention"] error:&error];
    check(pipeline && pipeline.threadExecutionWidth==32,"pipeline");
    NSString *mapping=@"const uint row = group.x * nsg + sg;";
    check([body componentsSeparatedByString:mapping].count==2,"unique query mapping");
    NSString *legacy=[body stringByReplacingOccurrencesOfString:mapping withString:@"const uint row = group.x;"];
    id<MTLLibrary> oldLibrary=[device newLibraryWithSource:[prefix stringByAppendingString:legacy] options:[MTLCompileOptions new] error:&error];
    check(oldLibrary!=nil,"legacy compile");
    id<MTLComputePipelineState> oldPipeline=[device newComputePipelineStateWithFunction:[oldLibrary newFunctionWithName:@"kernel_glm53_vision_attention"] error:&error];
    check(oldPipeline!=nil,"legacy pipeline");
    const uint32_t shapes[]={1,31,33,257,511,512,513,1444,4176,6600,8000};
    const unsigned groups[]={1,2,4,8,16,16,8,4,2,1};
    for(unsigned shape=0;shape<sizeof(shapes)/sizeof(shapes[0]);shape++) { @autoreleasepool {
        uint32_t rows=shapes[shape]; size_t bytes=(size_t)rows*1024*sizeof(float);
        id<MTLBuffer> q=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> k=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> v=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> out=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        float *reference=malloc(bytes); check(q&&k&&v&&out&&reference,"buffers");
        uint32_t rng=42;
        for(size_t i=0;i<bytes/4;i++) {
            rng=rng*1664525u+1013904223u; ((float*)q.contents)[i]=((int)(rng>>16)-32768)/8192.0f;
            rng=rng*1664525u+1013904223u; ((float*)k.contents)[i]=((int)(rng>>16)-32768)/8192.0f;
            rng=rng*1664525u+1013904223u; ((float*)v.contents)[i]=((int)(rng>>16)-32768)/8192.0f;
        }
        for(unsigned run=0;run<3;run++) for(unsigned j=0;j<sizeof(groups)/sizeof(groups[0]);j++) {
            unsigned nsg=groups[j]; check(nsg*32<=pipeline.maxTotalThreadsPerThreadgroup,"group size");
            memset(out.contents,0xff,bytes);
            id<MTLCommandBuffer> cb=[queue commandBuffer]; id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
            struct { uint32_t rows; float scale; } args={rows,0.125f};
            // First reference uses the old production row mapping. All other
            // launches exercise the new mapping, including one-group tails.
            [enc setComputePipelineState:(run==0&&j==0)?oldPipeline:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:q offset:0 atIndex:1]; [enc setBuffer:k offset:0 atIndex:2];
            [enc setBuffer:v offset:0 atIndex:3]; [enc setBuffer:out offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((rows+nsg-1)/nsg,16,1) threadsPerThreadgroup:MTLSizeMake(nsg*32,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            check(cb.status==MTLCommandBufferStatusCompleted,"GPU command failed");
            if(run==0&&j==0) memcpy(reference,out.contents,bytes);
            size_t bad=0; const float *actual=out.contents;
            for(size_t i=0;i<bytes/4;i++) if(!isfinite(actual[i]) || memcmp(actual+i,reference+i,4)) bad++;
            printf("VISION_ATTENTION rows=%u run=%u order=%u simdgroups=%u gpu_ms=%.6f bad=%zu\n",rows,run,j,nsg,(cb.GPUEndTime-cb.GPUStartTime)*1000,bad);
            fflush(stdout); check(bad==0,"exact parity");
        }
        free(reference);
    }}
    return 0;
}}
