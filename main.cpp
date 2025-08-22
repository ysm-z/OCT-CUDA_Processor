// main.cpp

#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <fstream>
#include <cmath>
#include <numeric>
#include <map>
#include <chrono>
#include <omp.h>
#include <fftw3.h>

#include "cpu_helpers.h"
#include "cuda_processor.h"


int main() {
    omp_set_num_threads(32);

    std::cout << "Initializing FFTW for multi-threading..." << std::endl;
    fftwf_init_threads();
    fftwf_plan_with_nthreads(omp_get_max_threads());

    ProcessingOptions options = {
        .step0_ApplySpectralShaping = false, 
        .step1_ApplyIntensityCorrection = false,
        .step2_RemoveDC_Interferogram = true,
        .step5_CompensateDispersion = false,
        .step6_ApplyWindowing = true,
        .step8_RemoveFixedPatternNoise = true,
        .step10_ApplyLogScale = true,
        .step11_CorrectBackwardScan = false,
        .step12_CorrectSinusoidalScan = false,
        .step13_SubtractBackgroundImage = true,
        .step14_FlattenImage = false,
        .step15_ReverseAScan = false,
        .apply_fft_filter = true,
        .apply_nlm_filter = false,
        .apply_thresholding = true,
      //.apply_morphological_opening = true,
        .apply_histogram_equalization = false,
        .auto_compensate_dispersion = false
    };

    ProcessingParameters params = {
        .dispersion_coeff_2nd = 0,
        .dispersion_coeff_3rd = 0,
        .nlm_patch_size = 7,
        .nlm_search_window = 11,
        .nlm_h = 15.0,
       // .threshold_ratio = 0.30f,
        .threshold_percentile = 85.0f,
        .morphological_kernel_size = 3,
        .dc_rolling_window_size = 71,
        .shaping_gaussian_center_pixel = 1920.0 / 2.0, // 스펙트럼의 중앙 픽셀 (예: 960)
        .shaping_gaussian_fwhm_pixel = 800.0,         // 필터의 폭 (FWHM). 이 값을 조절하여 대역폭 변경.
        .background_subtraction_scale = 0.5 //  (0.0 ~ 1.0 사이의 값)


    };

    std::cout << "===== SD-OCT 3D Volume Processing Program (v32.2 - Thread-Safe FFT) =====" << std::endl;
    auto start_time = std::chrono::high_resolution_clock::now();

    InitCUDA();
    std::vector<double> pixel_to_wavelength_map = load_csv_data(calib_file_path);
    KSpaceInfo k_info = create_k_space_info(pixel_to_wavelength_map);

    std::vector<double> correction_factors;
    if (options.step1_ApplyIntensityCorrection) {
        try {
            correction_factors = load_correction_factors(correction_factors_path);
            if (correction_factors.size() != Y_SCAN_POINTS_N) {
                std::cerr << "경고: 보정 계수의 개수(" << correction_factors.size()
                    << ")가 Y축 스캔 포인트 개수(" << Y_SCAN_POINTS_N
                    << ")와 일치하지 않습니다. 휘도 보정을 비활성화합니다." << std::endl;
                options.step1_ApplyIntensityCorrection = false;
            }
        }
        catch (const std::exception& e) {
            std::cerr << "경고: 보정 계수 로딩 실패 - " << e.what() << ". 휘도 보정을 비활성화합니다." << std::endl;
            options.step1_ApplyIntensityCorrection = false;
        }
    }

    if (options.auto_compensate_dispersion) {
        find_optimal_dispersion_gpu_wrapper(raw_data_path, k_info, params);
    }

    std::cout << "\n[1/4] Loading and Pre-processing RAW data on CPU..." << std::endl;
    const int total_a_scans = X_SCAN_POINTS_N * Y_SCAN_POINTS_N;
    std::vector<float> h_resampled_volume((size_t)total_a_scans * FFT_SIZE);

#pragma omp parallel for
 /*   for (int iy = 1; iy <= Y_SCAN_POINTS_N; iy++) {*/
    for (int iy = 1; iy <= Y_SCAN_POINTS_N; iy++) {
        char inFileName[256];
        sprintf_s(inFileName, "%s/V2_%04d.raw", raw_data_path.c_str(), iy);
        std::ifstream inFile(inFileName, std::ios::binary);
        if (!inFile) continue;

        std::vector<ui16> raw_bscan_data((size_t)X_SCAN_POINTS_N * ORIGINAL_IMAGE_X_LENGTH);
        inFile.read(reinterpret_cast<char*>(raw_bscan_data.data()), raw_bscan_data.size() * sizeof(ui16));
        inFile.close();

        for (int ix = 0; ix < X_SCAN_POINTS_N; ++ix) {
            std::vector<double> intensity_lambda_space(ORIGINAL_IMAGE_X_LENGTH);
            for (int k = 0; k < ORIGINAL_IMAGE_X_LENGTH; ++k) {
                intensity_lambda_space[k] = raw_bscan_data[(size_t)ix * ORIGINAL_IMAGE_X_LENGTH + k];
            }

            if (options.step0_ApplySpectralShaping) {
                apply_gaussian_spectral_shaping(intensity_lambda_space,
                    params.shaping_gaussian_center_pixel,
                    params.shaping_gaussian_fwhm_pixel);
            }


            /*if (options.step2_RemoveDC_Interferogram) {
                remove_dc_rolling_average(intensity_lambda_space, params.dc_rolling_window_size);
            }*/

            if (options.step2_RemoveDC_Interferogram) {
                double mean = std::accumulate(intensity_lambda_space.begin(), intensity_lambda_space.end(), 0.0) / intensity_lambda_space.size();
                for (auto& val : intensity_lambda_space) {
                    val -= mean;
                }
            }


            if (options.step1_ApplyIntensityCorrection) {
                double factor = correction_factors[iy - 1];
                for (double& val : intensity_lambda_space) {
                    val *= factor;
                }
            }

            std::vector<double> resampled_k_space(FFT_SIZE);
            resample_to_linear_k_space_cpu(k_info, intensity_lambda_space, resampled_k_space);

            if (options.step6_ApplyWindowing) {
                apply_hanning_window(resampled_k_space);
            }

            size_t a_scan_idx = (size_t)(iy - 1) * X_SCAN_POINTS_N + ix;
            for (int k = 0; k < FFT_SIZE; ++k) {
                h_resampled_volume[a_scan_idx * FFT_SIZE + k] = static_cast<float>(resampled_k_space[k]);
            }
        }
    }
    std::cout << "CPU Pre-processing complete." << std::endl;

    std::cout << "[2/4] Processing on GPU (Dispersion, FFT, Post-proc)..." << std::endl;
    std::vector<float> h_processed_volume;
    ProcessVolumeOnGPU(h_resampled_volume, h_processed_volume, options, params, k_info);

    std::cout << "[3/4] Finalizing on CPU..." << std::endl;
    const int volume_width = X_SCAN_POINTS_N;
    const int volume_height = OUTPUT_BMP_HEIGHT;
    const int processed_a_scan_depth = FFT_SIZE / 2;
    const size_t bscan_size_elements = (size_t)volume_width * processed_a_scan_depth;
   

    //std::vector<float> background_image_data;
    //if (options.step13_SubtractBackgroundImage) {
    //    try {
    //        std::cout << "  - Loading and processing background image..." << std::endl;
    //        background_image_data = load_and_process_background_raw(BACKGROUND_RAW_PATH, k_info, options, params);
    //    }
    //    catch (const std::exception& e) {
    //        std::cerr << "Background image processing failed: " << e.what() << std::endl;
    //        options.step13_SubtractBackgroundImage = false;
    //    }
    //}

    std::vector<std::vector<float>> all_backgrounds_data;
    if (options.step13_SubtractBackgroundImage) {
        try {
            std::cout << "  - Loading all 16 pre-processed background images..." << std::endl;
            all_backgrounds_data.resize(NUM_CHANNELS);

            for (int ch = 0; ch < NUM_CHANNELS; ++ch) {
                char bg_filename[256];
                sprintf_s(bg_filename, sizeof(bg_filename), PROCESSED_BACKGROUND_PATH_TEMPLATE.c_str(), ch + 1);
                all_backgrounds_data[ch] = load_processed_background(bg_filename, bscan_size_elements);
            }
        }
        catch (const std::exception& e) {
            std::cerr << "Background image loading failed: " << e.what() << std::endl;
            options.step13_SubtractBackgroundImage = false;
        }
    }




    std::vector<float> global_avg_profile;
    if (options.step8_RemoveFixedPatternNoise) {
        global_avg_profile = calculate_global_avg_a_scan(h_processed_volume, volume_width, processed_a_scan_depth, Y_SCAN_POINTS_N);
    }

    fftwf_plan plan_forward = nullptr;
    fftwf_plan plan_backward = nullptr;
    fftwf_complex* fft_buffer = nullptr;

    if (options.apply_fft_filter) {
        std::cout << "  - Creating FFTW plans for CPU post-processing..." << std::endl;
        fft_buffer = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * volume_width * processed_a_scan_depth);
        if (fft_buffer) {
            plan_forward = fftwf_plan_dft_2d(processed_a_scan_depth, volume_width, fft_buffer, fft_buffer, FFTW_FORWARD, FFTW_ESTIMATE);
            plan_backward = fftwf_plan_dft_2d(processed_a_scan_depth, volume_width, fft_buffer, fft_buffer, FFTW_BACKWARD, FFTW_ESTIMATE);
        }
        else {
            std::cerr << "Warning: Failed to allocate buffer for FFTW plans. Disabling FFT filter." << std::endl;
            options.apply_fft_filter = false;
        }
    }
#pragma omp parallel for
    //for (int iy = 0; iy < Y_SCAN_POINTS_N; iy++) {
    for (int iy = 0; iy < Y_SCAN_POINTS_N; iy++) {
        size_t slice_offset = (size_t)iy * bscan_size_elements;
        float* b_scan_ptr = h_processed_volume.data() + slice_offset;

        // --- 1단계: 형상 및 배경 보정 ---
        if (options.step13_SubtractBackgroundImage && !all_backgrounds_data.empty()) {
          
            int channel_index = (iy / Y_STEPS_PER_CHANNEL) % NUM_CHANNELS;

            if (channel_index < all_backgrounds_data.size() && !all_backgrounds_data[channel_index].empty()) {
               
                subtract_background_image(b_scan_ptr, all_backgrounds_data[channel_index].data(), bscan_size_elements, params.background_subtraction_scale);
            }
        }

        // --- 2단계: 노이즈 및 아티팩트 제거 ---
        if (options.step8_RemoveFixedPatternNoise) {
            remove_fixed_pattern_noise_global(b_scan_ptr, volume_width, processed_a_scan_depth, global_avg_profile);
        }

       
        if (options.apply_fft_filter && plan_forward && plan_backward) {
            apply_fft_filter(b_scan_ptr, volume_width, processed_a_scan_depth, plan_forward, plan_backward);
        }

        if (options.apply_nlm_filter) {
            apply_nlm_filter(b_scan_ptr, volume_width, processed_a_scan_depth, params.nlm_patch_size, params.nlm_search_window, params.nlm_h);
        }

      
        if (options.step12_CorrectSinusoidalScan) {
            correct_sinusoidal_scan(b_scan_ptr, volume_width, processed_a_scan_depth);
        }
        if (options.step14_FlattenImage) {
            flatten_bscan(b_scan_ptr, volume_width, processed_a_scan_depth);
        }

       
        if (options.apply_thresholding) {
            apply_thresholding(b_scan_ptr, volume_width, processed_a_scan_depth, params.threshold_percentile);
        }
        if (options.apply_morphological_opening) {
            apply_morphological_opening(b_scan_ptr, volume_width, processed_a_scan_depth, params.morphological_kernel_size);
        }

        if (options.apply_histogram_equalization) {
            apply_histogram_equalization(b_scan_ptr, volume_width, processed_a_scan_depth);
        }
        if (options.step15_ReverseAScan) {
            reverse_a_scans_in_bscan(b_scan_ptr, volume_width, processed_a_scan_depth);
        }
    }
    if (options.apply_fft_filter) {
        std::cout << "  - Destroying FFTW plans..." << std::endl;
        if (plan_forward) fftwf_destroy_plan(plan_forward);
        if (plan_backward) fftwf_destroy_plan(plan_backward);
        if (fft_buffer) fftwf_free(fft_buffer);
    }
    std::cout << "[4/4] Saving final volume data..." << std::endl;
    std::vector<float> final_volume_data((size_t)volume_width * volume_height * Y_SCAN_POINTS_N);
    truncate_volume(h_processed_volume, final_volume_data, volume_width, processed_a_scan_depth, Y_SCAN_POINTS_N, volume_height);
    save_volume_data_as_8bit(VOLUME_OUTPUT_PATH, final_volume_data, volume_width, volume_height, Y_SCAN_POINTS_N);

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end_time - start_time;
    std::cout << "\nTotal processing time: " << elapsed.count() << " seconds" << std::endl;

    CleanupCUDA();

  
    // fftwf_destroy_plan(plan_forward);
    // fftwf_destroy_plan(plan_backward);
    // fftwf_free(fft_buffer);

    fftwf_cleanup_threads();
    return 0;
}