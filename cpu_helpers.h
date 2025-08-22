#pragma once

#include "cuda_processor.h"
#include <vector>
#include <string>
#include <fftw3.h>


KSpaceInfo create_k_space_info(const std::vector<double>& pixel_to_wavelength_map);
void resample_to_linear_k_space_cpu(const KSpaceInfo& k_info, const std::vector<double>& intensities_source, std::vector<double>& intensities_resampled);
void apply_hanning_window(std::vector<double>& data);
std::vector<double> load_csv_data(const std::string& filepath);
std::vector<double> load_correction_factors(const std::string& filepath);
void save_volume_data_as_8bit(const std::string& filepath, const std::vector<float>& volume_data, int width, int height, int depth);
void truncate_volume(const std::vector<float>& source_volume, std::vector<float>& dest_volume, int width, int src_depth, int num_slices, int dest_depth);
//std::vector<float> load_and_process_background_raw(const std::string& filepath, const KSpaceInfo& k_info, const ProcessingOptions& options, const ProcessingParameters& params);
void subtract_background_image(float* bscan_ptr, const float* background_ptr, size_t num_elements, float scale); // ★ 수정된 선언
std::vector<float> calculate_global_avg_a_scan(const std::vector<float>& volume_data, int width, int height, int depth);
std::vector<float> load_processed_background(const std::string& filepath, size_t expected_elements);


void remove_fixed_pattern_noise_global(float* bscan_ptr, int width, int height, const std::vector<float>& global_avg_profile);
//void subtract_background_image(float* bscan_ptr, const float* background_ptr, size_t num_elements);
//void apply_thresholding(float* image_ptr, size_t num_elements, float threshold_ratio);
void apply_thresholding(float* image_ptr, int width, int height, float percentile);
void apply_morphological_opening(float* image_ptr, int width, int height, int kernel_size);
void correct_sinusoidal_scan(float* bscan_ptr, int width, int height);

//void subtract_background_image(float* bscan_ptr, const float* background_ptr, size_t num_elements);



void apply_fft_filter(float* bscan_ptr, int width, int height, fftwf_plan plan_forward, fftwf_plan plan_backward);

void apply_nlm_filter(float* bscan_ptr, int width, int height, int patch_size, int search_window, double h);
void reverse_a_scans_in_bscan(float* bscan_ptr, int width, int height);
void flip_bscan_horizontally(float* bscan_ptr, int width, int height);
void apply_histogram_equalization(float* bscan_ptr, int width, int height);
void flatten_bscan(float* bscan_ptr, int width, int height);
void remove_dc_rolling_average(std::vector<double>& data, int window_size);
void apply_gaussian_spectral_shaping(std::vector<double>& spectrum, double center_pixel, double fwhm_pixel);
