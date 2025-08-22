#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <fstream>
#include <numeric>
#include <map>
#include <omp.h>

#include <cuda_runtime.h>
#include <cufft.h>
#include <device_launch_parameters.h>

#include "cuda_processor.h"
#include "cpu_helpers.h"


static void HandleError(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s in %s at line %d\n", cudaGetErrorString(err), file, line);
        cudaDeviceReset();
        exit(EXIT_FAILURE);
    }
}
#define CHECK_CUDA_ERROR(val) HandleError((val), __FILE__, __LINE__)

// --- GPU 커널 선언 ---
__global__ void CompensateAndPackageKernel(const float* resampled_volume, cufftComplex* kspace_volume, int total_a_scans, double c2, double c3, double k_max, double delta_k, double k0);
__global__ void PostProcessAndLayoutKernel(const cufftComplex* fft_result, float* final_volume_output, int num_ascans_in_batch, int depth, bool apply_log);
__global__ void CalculateMagnitudeKernel(const cufftComplex* fft_ascan, float* magnitude_ascan, int size);
__global__ void CalculateSquaredGradientKernel(const float* magnitude_ascan, float* squared_gradient, int size);


static int get_optimal_batch_size() {
    size_t free_mem, total_mem;
    CHECK_CUDA_ERROR(cudaMemGetInfo(&free_mem, &total_mem));

    std::cout << "  - GPU VRAM: " << free_mem / (1024 * 1024) << " MB free / "
        << total_mem / (1024 * 1024) << " MB total" << std::endl;

    size_t mem_per_bscan_input = (size_t)X_SCAN_POINTS_N * FFT_SIZE * sizeof(float);
    size_t mem_per_bscan_fft = (size_t)X_SCAN_POINTS_N * FFT_SIZE * sizeof(cufftComplex);
    size_t mem_per_bscan_processed = (size_t)X_SCAN_POINTS_N * (FFT_SIZE / 2) * sizeof(float);
    size_t total_mem_per_bscan = mem_per_bscan_input + mem_per_bscan_fft + mem_per_bscan_processed;

    const double VRAM_USAGE_RATIO = 0.85;
    size_t usable_mem = static_cast<size_t>(free_mem * VRAM_USAGE_RATIO);
    int optimal_batch_size = static_cast<int>(usable_mem / total_mem_per_bscan);

    if (optimal_batch_size == 0) {
        if (total_mem_per_bscan > free_mem) {
            std::cerr << "!!! FATAL ERROR: Not enough VRAM to process even a single B-scan." << std::endl;
            exit(EXIT_FAILURE);
        }
        optimal_batch_size = 1;
    }

    std::cout << "  - Optimal B-scan batch size determined: " << optimal_batch_size << std::endl;
    return optimal_batch_size;
}

// 초기화/정리 함수
void InitCUDA() { CHECK_CUDA_ERROR(cudaSetDevice(0)); }
void CleanupCUDA() { cudaDeviceReset(); }


// 배치 처리 내부 함수
static void ProcessBatchOnGPU_Internal(
    const float* h_resampled_volume_ptr,
    float* h_processed_volume_ptr,
    int batch_start_bscan_idx,
    int bscans_in_this_batch,
    const ProcessingOptions& options,
    const ProcessingParameters& params,
    const KSpaceInfo& k_info)
{
    int ascans_in_this_batch = bscans_in_this_batch * X_SCAN_POINTS_N;
    const int depth = FFT_SIZE / 2;

    float* d_resampled_batch;
    cufftComplex* d_fft_batch;
    float* d_processed_batch;

    size_t resampled_batch_bytes = (size_t)ascans_in_this_batch * FFT_SIZE * sizeof(float);
    size_t fft_batch_bytes = (size_t)ascans_in_this_batch * FFT_SIZE * sizeof(cufftComplex);
    size_t processed_batch_bytes = (size_t)ascans_in_this_batch * depth * sizeof(float);

    CHECK_CUDA_ERROR(cudaMalloc(&d_resampled_batch, resampled_batch_bytes));
    CHECK_CUDA_ERROR(cudaMalloc(&d_fft_batch, fft_batch_bytes));
    CHECK_CUDA_ERROR(cudaMalloc(&d_processed_batch, processed_batch_bytes));

    size_t host_offset_elements = (size_t)batch_start_bscan_idx * X_SCAN_POINTS_N * FFT_SIZE;
    CHECK_CUDA_ERROR(cudaMemcpy(d_resampled_batch, h_resampled_volume_ptr + host_offset_elements, resampled_batch_bytes, cudaMemcpyHostToDevice));

    dim3 threadsPerBlock_1D(256);
    dim3 numBlocks_1D((ascans_in_this_batch + threadsPerBlock_1D.x - 1) / threadsPerBlock_1D.x);

    double k0 = (k_info.k_min_target + k_info.k_max_target) / 2.0;

    CompensateAndPackageKernel << <numBlocks_1D, threadsPerBlock_1D >> > (
        d_resampled_batch, d_fft_batch, ascans_in_this_batch,
        options.step5_CompensateDispersion ? params.dispersion_coeff_2nd : 0.0,
        options.step5_CompensateDispersion ? params.dispersion_coeff_3rd : 0.0,
        k_info.k_max_target, k_info.delta_k, k0);
    CHECK_CUDA_ERROR(cudaGetLastError());

    cufftHandle plan;
    cufftPlan1d(&plan, FFT_SIZE, CUFFT_C2C, ascans_in_this_batch);
    cufftExecC2C(plan, d_fft_batch, d_fft_batch, CUFFT_FORWARD);
    CHECK_CUDA_ERROR(cudaGetLastError());

    dim3 grid_dim_2D((ascans_in_this_batch + 15) / 16, (depth + 15) / 16);
    dim3 block_dim_2D(16, 16);
    PostProcessAndLayoutKernel << <grid_dim_2D, block_dim_2D >> > (d_fft_batch, d_processed_batch, ascans_in_this_batch, depth, options.step10_ApplyLogScale);
    CHECK_CUDA_ERROR(cudaGetLastError());

    size_t processed_host_offset_elements = (size_t)batch_start_bscan_idx * X_SCAN_POINTS_N * depth;
    CHECK_CUDA_ERROR(cudaMemcpy(h_processed_volume_ptr + processed_host_offset_elements, d_processed_batch, processed_batch_bytes, cudaMemcpyDeviceToHost));

    cufftDestroy(plan);
    cudaFree(d_resampled_batch);
    cudaFree(d_fft_batch);
    cudaFree(d_processed_batch);
}


void ProcessVolumeOnGPU(
    const std::vector<float>& h_resampled_volume,
    std::vector<float>& h_processed_volume,
    const ProcessingOptions& options,
    const ProcessingParameters& params,
    const KSpaceInfo& k_info)
{
    const int BATCH_SIZE_IN_BSCANS = get_optimal_batch_size();
    const size_t processed_a_scan_depth = FFT_SIZE / 2;
    h_processed_volume.resize((size_t)X_SCAN_POINTS_N * Y_SCAN_POINTS_N * processed_a_scan_depth);

    int processed_bscans = 0;
    while (processed_bscans < Y_SCAN_POINTS_N) {
        int bscans_in_this_batch = std::min(BATCH_SIZE_IN_BSCANS, Y_SCAN_POINTS_N - processed_bscans);

        std::cout << "  - Processing B-scan batch on GPU: " << processed_bscans << " to " << processed_bscans + bscans_in_this_batch - 1
            << " / " << Y_SCAN_POINTS_N << std::endl;

        ProcessBatchOnGPU_Internal(
            h_resampled_volume.data(),
            h_processed_volume.data(),
            processed_bscans,
            bscans_in_this_batch,
            options, params, k_info
        );
        processed_bscans += bscans_in_this_batch;
    }
}



void find_optimal_dispersion_gpu(const std::vector<float>& resampled_ascan, ProcessingParameters& params, const KSpaceInfo& k_info)
{
    std::cout << "\n[0.5/4] Optimizing dispersion on GPU..." << std::endl;

    float* d_resampled_ascan;
    cufftComplex* d_fft_ascan;
    float* d_magnitude_ascan;
    float* d_squared_gradient;

    const int depth = FFT_SIZE / 2;
    const int gradient_size = depth - 1;

    CHECK_CUDA_ERROR(cudaMalloc(&d_resampled_ascan, FFT_SIZE * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_fft_ascan, FFT_SIZE * sizeof(cufftComplex)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_magnitude_ascan, depth * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_squared_gradient, gradient_size * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMemcpy(d_resampled_ascan, resampled_ascan.data(), FFT_SIZE * sizeof(float), cudaMemcpyHostToDevice));

    double best_coeff = params.dispersion_coeff_2nd;
    double max_sharpness = 0.0;
    const double search_start = -2.0e-2;
    const double search_end = 2.0e-2;
    const int search_steps = 1000;
    const double step_size = (search_end - search_start) / search_steps;

    cufftHandle plan;
    cufftPlan1d(&plan, FFT_SIZE, CUFFT_C2C, 1);

    std::vector<float> h_squared_gradient(gradient_size);

    for (int i = 0; i <= search_steps; ++i) {
        double current_coeff = search_start + i * step_size;
        double k0 = (k_info.k_min_target + k_info.k_max_target) / 2.0;

        CompensateAndPackageKernel << <1, 256 >> > (d_resampled_ascan, d_fft_ascan, 1, current_coeff, params.dispersion_coeff_3rd, k_info.k_max_target, k_info.delta_k, k0);
        cufftExecC2C(plan, d_fft_ascan, d_fft_ascan, CUFFT_FORWARD);

        dim3 threads(256);
        dim3 blocks_mag((depth + threads.x - 1) / threads.x);
        CalculateMagnitudeKernel << <blocks_mag, threads >> > (d_fft_ascan, d_magnitude_ascan, depth);

 
        dim3 blocks_grad((gradient_size + threads.x - 1) / threads.x);
        CalculateSquaredGradientKernel << <blocks_grad, threads >> > (d_magnitude_ascan, d_squared_gradient, depth);
        CHECK_CUDA_ERROR(cudaMemcpy(h_squared_gradient.data(), d_squared_gradient, gradient_size * sizeof(float), cudaMemcpyDeviceToHost));

        double current_sharpness = 0.0;
        for (const auto& val : h_squared_gradient) {
            current_sharpness += val;
        }

        if (current_sharpness > max_sharpness) {
            max_sharpness = current_sharpness;
            best_coeff = current_coeff;
        }
    }

    params.dispersion_coeff_2nd = best_coeff;
    std::cout << "  - Optimal dispersion coefficient (c2) found: " << best_coeff << " (Sharpness: " << max_sharpness << ")" << std::endl;

    cufftDestroy(plan);
    cudaFree(d_resampled_ascan);
    cudaFree(d_fft_ascan);
    cudaFree(d_magnitude_ascan);
    cudaFree(d_squared_gradient);
}

void find_optimal_dispersion_gpu_wrapper(const std::string& raw_data_path, const KSpaceInfo& k_info, ProcessingParameters& params)
{
    std::vector<float> resampled_ascan(FFT_SIZE);
    char testFileName[256];
    sprintf_s(testFileName, "%s/V2_%04d.raw", raw_data_path.c_str(), 1);
    std::ifstream inFile(testFileName, std::ios::binary);
    if (!inFile) {
        std::cerr << "  - WARNING: Cannot open test file for auto dispersion compensation." << std::endl;
        return;
    }

    inFile.seekg((size_t)(X_SCAN_POINTS_N / 2) * ORIGINAL_IMAGE_X_LENGTH * sizeof(ui16));
    std::vector<ui16> raw_ascan(ORIGINAL_IMAGE_X_LENGTH);
    inFile.read(reinterpret_cast<char*>(raw_ascan.data()), raw_ascan.size() * sizeof(ui16));
    inFile.close();

    std::vector<double> intensity_lambda(raw_ascan.begin(), raw_ascan.end());
    double mean = std::accumulate(intensity_lambda.begin(), intensity_lambda.end(), 0.0) / intensity_lambda.size();
    for (auto& val : intensity_lambda) val -= mean;

    std::vector<double> resampled_k_space(FFT_SIZE);
    resample_to_linear_k_space_cpu(k_info, intensity_lambda, resampled_k_space);
    apply_hanning_window(resampled_k_space);

    for (int i = 0; i < FFT_SIZE; ++i) resampled_ascan[i] = static_cast<float>(resampled_k_space[i]);

    find_optimal_dispersion_gpu(resampled_ascan, params, k_info);
}


__global__ void CompensateAndPackageKernel(const float* resampled_volume, cufftComplex* kspace_volume, int total_a_scans, double c2, double c3, double k_max, double delta_k, double k0) {
    int global_a_scan_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_a_scan_idx >= total_a_scans) return;

    const float* resampled_ascan = resampled_volume + (size_t)global_a_scan_idx * FFT_SIZE;

    for (int i = 0; i < FFT_SIZE; ++i) {
        float intensity = resampled_ascan[i];
        float final_real = intensity;
        float final_imag = 0.0f;

        if (c2 != 0.0 || c3 != 0.0) {
            double current_k = k_max - (double)i * delta_k;
            double delta_k_val = current_k - k0;
            double phase_correction = c2 * delta_k_val * delta_k_val + c3 * delta_k_val * delta_k_val * delta_k_val;
            final_real = intensity * cosf(phase_correction);
            final_imag = intensity * sinf(phase_correction);
        }

        int buffer_idx = (size_t)global_a_scan_idx * FFT_SIZE + i;
        kspace_volume[buffer_idx].x = final_real;
        kspace_volume[buffer_idx].y = final_imag;
    }
}

__global__ void PostProcessAndLayoutKernel(const cufftComplex* fft_result, float* final_volume_output, int num_ascans_in_batch, int depth, bool apply_log) {
    int global_ascan_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int y_depth = blockIdx.y * blockDim.y + threadIdx.y;

    if (global_ascan_idx >= num_ascans_in_batch || y_depth >= depth) {
        return;
    }

    int bscan_idx_in_batch = global_ascan_idx / X_SCAN_POINTS_N;
    int x_in_bscan = global_ascan_idx % X_SCAN_POINTS_N;

    size_t output_idx = (size_t)bscan_idx_in_batch * X_SCAN_POINTS_N * depth +
        (size_t)y_depth * X_SCAN_POINTS_N +
        x_in_bscan;

    size_t input_idx = (size_t)global_ascan_idx * FFT_SIZE + y_depth;
    float final_value;
    if (y_depth == 0) {
        final_value = 0.0f;
    }
    else {
        cufftComplex val = fft_result[input_idx];
        float magnitude = sqrtf(val.x * val.x + val.y * val.y);
        if (apply_log) {
            final_value = 20.0f * log10f(1.0f + magnitude);
        }
        else {
            final_value = magnitude;
        }
    }

    final_volume_output[output_idx] = final_value;
}

__global__ void CalculateMagnitudeKernel(const cufftComplex* fft_ascan, float* magnitude_ascan, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    if (idx == 0) {
        magnitude_ascan[idx] = 0.0f;
    }
    else {
        cufftComplex val = fft_ascan[idx];
        magnitude_ascan[idx] = sqrtf(val.x * val.x + val.y * val.y);
    }
}

__global__ void CalculateSquaredGradientKernel(const float* magnitude_ascan, float* squared_gradient, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size - 1) return;

    float diff = magnitude_ascan[idx + 1] - magnitude_ascan[idx];
    squared_gradient[idx] = diff * diff;
}
