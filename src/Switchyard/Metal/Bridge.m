#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// C ABI for the single synchronous vocabulary projection. ARC owns all Metal
// objects until the managed SafeHandle releases the retained projection.
typedef struct {
    uint32_t blocks, rows, quantized;
} Shape;

@interface SYProjection : NSObject {
@public
    Shape shape;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> weights, input, scales, logits;
}
@end

@implementation SYProjection
@end

static void report(char *message, NSString *text) {
    snprintf(message, 1024, "%s", text.UTF8String ?: "Metal error");
}

// Each SIMD lane processes one block. Put the same four codes from adjacent
// blocks next to one another so each char4 load reads a contiguous region.
// Scales follow the codes. Pack directly into the GPU's shared buffer.
static void pack(uint8_t *dst, const uint8_t *src, Shape shape, uint32_t group) {
    uint8_t *scales = dst + (size_t)shape.rows * shape.blocks * 32;
    for (size_t row = 0; row < shape.rows; row++) {
        size_t first = (row - row % group) * shape.blocks + row % group;
        for (size_t b = 0; b < shape.blocks; b++) {
            const uint8_t *block = src + (first + b * group) * 34;
            memcpy(scales + 2 * (row * shape.blocks + b), block, 2);
            for (size_t j = 0; j < 8; j++)
                memcpy(dst + 4 * ((8 * row + j) * shape.blocks + b), block + 2 + j * 4, 4);
        }
    }
}

void *sy_create(const char *source, const void *bytes, uint32_t columns, uint32_t rows,
                uint32_t rowGroup, uint32_t quantized, char *message) {
    @autoreleasepool {
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        if (!gpu) {
            report(message, @"No Metal device available.");
            return NULL;
        }
        NSError *error = nil;
        id<MTLLibrary> library = [gpu newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                   options:nil error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"project"];
        if (!function) {
            report(message, error.localizedDescription ?: @"Metal shader has no project function.");
            return NULL;
        }
        SYProjection *p = [SYProjection new];
        p->shape = (Shape){ columns / 32, rows, quantized };
        p->queue = [gpu newCommandQueue];
        p->pipeline = [gpu newComputePipelineStateWithFunction:function error:&error];
        if (!p->queue || !p->pipeline) {
            report(message, error.localizedDescription ?: @"Could not initialize Metal pipeline.");
            return NULL;
        }
        if (p->pipeline.threadExecutionWidth != 32 || p->pipeline.maxTotalThreadsPerThreadgroup < 128) {
            report(message, @"Metal projection requires 32-wide SIMD and 128 threads per group.");
            return NULL;
        }
        NSUInteger size = (NSUInteger)rows * p->shape.blocks * 34;
        if (size > gpu.maxBufferLength) {
            report(message, @"Vocabulary weights exceed the maximum Metal buffer size.");
            return NULL;
        }
        p->weights = [gpu newBufferWithLength:size options:MTLResourceStorageModeShared];
        p->input = [gpu newBufferWithLength:columns * (quantized ? 1UL : sizeof(float)) options:MTLResourceStorageModeShared];
        p->scales = [gpu newBufferWithLength:p->shape.blocks * sizeof(float) options:MTLResourceStorageModeShared];
        p->logits = [gpu newBufferWithLength:rows * sizeof(float) options:MTLResourceStorageModeShared];
        if (!p->weights || !p->input || !p->scales || !p->logits) {
            report(message, @"Could not allocate Metal buffers.");
            return NULL;
        }
        pack(p->weights.contents, bytes, p->shape, rowGroup);
        report(message, gpu.name);
        return (__bridge_retained void *)p;
    }
}

int sy_project(void *handle, const float *input, const int8_t *codes, const float *scales,
               float *logits, char *message) {
    @autoreleasepool {
        SYProjection *p = (__bridge SYProjection *)handle;
        if (p->shape.quantized) {
            memcpy(p->input.contents, codes, p->input.length);
            memcpy(p->scales.contents, scales, p->scales.length);
        } else {
            memcpy(p->input.contents, input, p->input.length);
        }
        id<MTLCommandBuffer> commands = [p->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        if (!encoder) {
            report(message, @"Could not create Metal command encoder.");
            return 0;
        }
        [encoder setComputePipelineState:p->pipeline];
        [encoder setBuffer:p->weights offset:0 atIndex:0];
        [encoder setBuffer:p->input offset:0 atIndex:1];
        [encoder setBuffer:p->scales offset:0 atIndex:2];
        [encoder setBuffer:p->logits offset:0 atIndex:3];
        [encoder setBytes:&p->shape length:sizeof(Shape) atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake((p->shape.rows + 3) / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) {
            report(message, commands.error.localizedDescription ?: @"Metal dispatch failed.");
            return 0;
        }
        memcpy(logits, p->logits.contents, p->logits.length);
        return 1;
    }
}

void sy_release(void *handle) {
    @autoreleasepool {
        (void)CFBridgingRelease(handle);
    }
}
