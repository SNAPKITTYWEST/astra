// attention_cublas.cu
// nvcc -O3 -arch=sm_80 attention_cublas.cu -lcublas -o attention

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA_CHECK(x) do { \
  cudaError_t e = (x); \
  if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); \
    std::exit(EXIT_FAILURE); \
  } \
} while (0)

#define CUBLAS_CHECK(x) do { \
  cublasStatus_t s = (x); \
  if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error\n"); \
    std::exit(EXIT_FAILURE); \
  } \
} while (0)

__global__ void project_kernel(
    const float* x,
    const float* w,
    const float* b,
    float* y,
    int tokens,
    int hidden,
    int heads,
    int head_dim
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = tokens * heads * head_dim;

    if (index >= total) return;

    int d = index % head_dim;
    int h = (index / head_dim) % heads;
    int t = index / (heads * head_dim);

    float value = b ? b[h * head_dim + d] : 0.0f;

    for (int k = 0; k < hidden; ++k) {
        value += x[t * hidden + k] *
                 w[(h * head_dim + d) * hidden + k];
    }

    y[index] = value;
}

__global__ void causal_mask_scale_kernel(
    float* scores,
    int tokens,
    int heads,
    float scale
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = heads * tokens * tokens;

    if (index >= total) return;

    int q = index % tokens;
    int k = (index / tokens) % tokens;

    if (k > q) {
        scores[index] = -INFINITY;
    } else {
        scores[index] *= scale;
    }
}

__global__ void softmax_kernel(
    float* scores,
    int tokens,
    int heads
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int total_rows = heads * tokens;

    if (row >= total_rows) return;

    int offset = row * tokens;
    float maximum = -INFINITY;

    for (int i = 0; i < tokens; ++i) {
        maximum = fmaxf(maximum, scores[offset + i]);
    }

    float sum = 0.0f;

    for (int i = 0; i < tokens; ++i) {
        float value = expf(scores[offset + i] - maximum);
        scores[offset + i] = value;
        sum += value;
    }

    float inverse_sum = 1.0f / fmaxf(sum, 1e-12f);

    for (int i = 0; i < tokens; ++i) {
        scores[offset + i] *= inverse_sum;
    }
}

__global__ void residual_kernel(
    float* output,
    const float* input,
    int count
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < count) {
        output[index] += input[index];
    }
}

__global__ void rmsnorm_kernel(
    float* output,
    const float* input,
    const float* weight,
    int tokens,
    int hidden,
    float epsilon
) {
    int token = blockIdx.x;

    if (token >= tokens) return;

    float sum = 0.0f;

    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float value = input[token * hidden + d];
        sum += value * value;
    }

    __shared__ float shared_sum;
    __shared__ float shared_inv;

    if (threadIdx.x == 0) {
        shared_sum = 0.0f;
    }

    __syncthreads();

    atomicAdd(&shared_sum, sum);

    __syncthreads();

    if (threadIdx.x == 0) {
        shared_inv = rsqrtf(shared_sum / hidden + epsilon);
    }

    __syncthreads();

    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        output[token * hidden + d] =
            input[token * hidden + d] *
            shared_inv *
            weight[d];
    }
}

struct AttentionConfig {
    int tokens;
    int hidden;
    int heads;
    int head_dim;
    float epsilon;
};

struct AttentionBuffers {
    float* q;
    float* k;
    float* v;
    float* scores;
    float* context;
    float* projected;
};

class CublasAttention {
public:
    CublasAttention(
        const AttentionConfig& config,
        cublasHandle_t handle
    )
        : config_(config), handle_(handle) {
        allocate();
    }

    ~CublasAttention() {
        release();
    }

    void forward(
        const float* input,
        float* output,
        const float* q_weight,
        const float* k_weight,
        const float* v_weight,
        const float* o_weight,
        const float* norm_weight,
        const float* q_bias = nullptr,
        const float* k_bias = nullptr,
        const float* v_bias = nullptr,
        const float* o_bias = nullptr
    ) {
        int tokens = config_.tokens;
        int hidden = config_.hidden;
        int heads = config_.heads;
        int head_dim = config_.head_dim;

        int projection_count = tokens * heads * head_dim;
        int projection_blocks = (projection_count + 255) / 256;

        project_kernel<<<projection_blocks, 256>>>(
            input,
            q_weight,
            q_bias,
            buffers_.q,
            tokens,
            hidden,
            heads,
            head_dim
        );

        project_kernel<<<projection_blocks, 256>>>(
            input,
            k_weight,
            k_bias,
            buffers_.k,
            tokens,
            hidden,
            heads,
            head_dim
        );

        project_kernel<<<projection_blocks, 256>>>(
            input,
            v_weight,
            v_bias,
            buffers_.v,
            tokens,
            hidden,
            heads,
            head_dim
        );

        CUDA_CHECK(cudaGetLastError());

        const float alpha = 1.0f;
        const float beta = 0.0f;

        int matrix_rows = tokens;
        int matrix_cols = tokens;
        int matrix_inner = head_dim;

        for (int head = 0; head < heads; ++head) {
            const float* q_head =
                buffers_.q + head * tokens * head_dim;

            const float* k_head =
                buffers_.k + head * tokens * head_dim;

            float* score_head =
                buffers_.scores + head * tokens * tokens;

            CUBLAS_CHECK(cublasSgemm(
                handle_,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                matrix_rows,
                matrix_cols,
                matrix_inner,
                &alpha,
                q_head,
                matrix_rows,
                k_head,
                matrix_cols,
                &beta,
                score_head,
                matrix_rows
            ));
        }

        int score_count = heads * tokens * tokens;
        int score_blocks = (score_count + 255) / 256;

        causal_mask_scale_kernel<<<score_blocks, 256>>>(
            buffers_.scores,
            tokens,
            heads,
            1.0f / sqrtf(static_cast<float>(head_dim))
        );

        int rows = heads * tokens;
        int row_blocks = (rows + 255) / 256;

        softmax_kernel<<<row_blocks, 256>>>(
            buffers_.scores,
            tokens,
            heads
        );

        CUDA_CHECK(cudaGetLastError());

        for (int head = 0; head < heads; ++head) {
            const float* score_head =
                buffers_.scores + head * tokens * tokens;

            const float* v_head =
                buffers_.v + head * tokens * head_dim;

            float* context_head =
                buffers_.context + head * tokens * head_dim;

            CUBLAS_CHECK(cublasSgemm(
                handle_,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                tokens,
                head_dim,
                tokens,
                &alpha,
                score_head,
                tokens,
                v_head,
                tokens,
                &beta,
                context_head,
                tokens
            ));
        }

        project_kernel<<<projection_blocks, 256>>>(
            buffers_.context,
            o_weight,
            o_bias,
            buffers_.projected,
            tokens,
            hidden,
            1,
            hidden
        );

        int output_count = tokens * hidden;
        int output_blocks = (output_count + 255) / 256;

        residual_kernel<<<output_blocks, 256>>>(
            buffers_.projected,
            input,
            output_count
        );

        rmsnorm_kernel<<<tokens, 256>>>(
            output,
            buffers_.projected,
            norm_weight,
            tokens,
            hidden,
            config_.epsilon
        );

        CUDA_CHECK(cudaGetLastError());
    }

private:
    AttentionConfig config_;
    cublasHandle_t handle_{};
    AttentionBuffers buffers_{};

    void allocate() {
        int tokens = config_.tokens;
        int hidden = config_.hidden;
        int heads = config_.heads;
        int head_dim = config_.head_dim;

        CUDA_CHECK(cudaMalloc(
            &buffers_.q,
            tokens * heads * head_dim * sizeof(float)
        ));

        CUDA_CHECK(cudaMalloc(
            &buffers_.k,
            tokens * heads * head_dim * sizeof(float)
        ));

        CUDA_CHECK(cudaMalloc(
            &buffers_.v,
            tokens * heads * head_dim * sizeof(float)
        ));

        CUDA_CHECK(cudaMalloc(
            &buffers_.scores,
            heads * tokens * tokens * sizeof(float)
        ));

        CUDA_CHECK(cudaMalloc(
            &buffers_.context,
            tokens * heads * head_dim * sizeof(float)
        ));

        CUDA_CHECK(cudaMalloc(
            &buffers_.projected,
            tokens * hidden * sizeof(float)
        ));
    }

    void release() {
        cudaFree(buffers_.q);
        cudaFree(buffers_.k);
        cudaFree(buffers_.v);
        cudaFree(buffers_.scores);
        cudaFree(buffers_.context);
        cudaFree(buffers_.projected);
    }
};

extern "C" void run_cublas_attention(
    const float* input,
    float* output,
    const float* q_weight,
    const float* k_weight,
    const float* v_weight,
    const float* o_weight,
    const float* norm_weight,
    int tokens,
    int hidden,
    int heads,
    int head_dim
) {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    AttentionConfig config{
        tokens,
        hidden,
        heads,
        head_dim,
        1e-5f
    };

    CublasAttention attention(config, handle);

    attention.forward(
        input,
        output,
        q_weight,
        k_weight,
        v_weight,
        o_weight,
        norm_weight
    );

    CUDA_CHECK(cudaDeviceSynchronize());
    CUBLAS_CHECK(cublasDestroy(handle));
}
