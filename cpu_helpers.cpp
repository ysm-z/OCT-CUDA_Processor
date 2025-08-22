// cpu_helpers.cpp

#include "cpu_helpers.h"
#include <iostream>
#include <stdexcept>
#include <fstream>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <vector>
#include <string>
#include <sstream>
#include <fftw3.h>

// --- 전역 상수 정의 ---
const std::string raw_data_path = "C:/V2Test/MikroTronTest/RawData_Broken_OLED_250807";
//const std::string raw_data_path = "C:/smy/v2_Test/rawdata_ref";
const std::string calib_file_path = "C:/smy/v2_Test/in/calibration.csv";
//const std::string BACKGROUND_RAW_PATH = "C:/smy/v2_Test/volume_8bit_cuda_pattern_refx.raw";
const std::string PROCESSED_BACKGROUND_PATH_TEMPLATE = "C:/smy/v2_Test/Processed_Backgrounds/processed_background_ch%02d.bin";
const std::string VOLUME_OUTPUT_PATH = "C:/smy/v2_Test/volume_8bit_cuda.raw";
const std::string correction_factors_path = "C:/smy/v2_Test/in/calibration_factors.csv";


#pragma pack(push, 1)
struct BMPFileHeader { unsigned short bfType; unsigned int bfSize; unsigned short bfReserved1; unsigned short bfReserved2; unsigned int bfOffBits; };
struct BMPInfoHeader { unsigned int biSize; int biWidth; int biHeight; unsigned short biPlanes; unsigned short biBitCount; unsigned int biCompression; unsigned int biSizeImage; int biXPelsPerMeter; int biYPelsPerMeter; unsigned int biClrUsed; unsigned int biClrImportant; };
#pragma pack(pop)

std::vector<double> load_correction_factors(const std::string& filepath) {
    std::vector<double> factors;
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("보정 계수 파일을 열 수 없습니다: " + filepath);
    }
    std::string line, cell;
    std::getline(file, line);
    while (std::getline(file, line)) {
        std::stringstream lineStream(line);
        std::getline(lineStream, cell, ',');
        std::getline(lineStream, cell, ',');
        if (std::getline(lineStream, cell, ',')) {
            try {
                factors.push_back(std::stod(cell));
            }
            catch (const std::invalid_argument& e) {
                std::cerr << "경고: CSV 파싱 중 유효하지 않은 숫자 발견. 라인: " << line 
                    << "(오류:" <<e.what() <<")" <<std::endl;
            }
        }
    }
    std::cout << factors.size() << "개의 휘도 보정 계수를 로드했습니다." << std::endl;
    return factors;
}


KSpaceInfo create_k_space_info(const std::vector<double>& pixel_to_wavelength_map) {
    KSpaceInfo k_info;
    if (USE_CUSTOM_WAVELENGTH_RANGE) {
        std::cout << "Using custom wavelength range: "
            << CUSTOM_WAVELENGTH_START << "nm to "
            << CUSTOM_WAVELENGTH_END << "nm" << std::endl;
        const double lambda_min = CUSTOM_WAVELENGTH_START;
        const double lambda_max = CUSTOM_WAVELENGTH_END;
        k_info.k_max_target = 2.0 * PI / (lambda_min * 1e-9);
        k_info.k_min_target = 2.0 * PI / (lambda_max * 1e-9);

    }
    else {
        k_info.k_source.resize(pixel_to_wavelength_map.size());
        for (size_t i = 0; i < pixel_to_wavelength_map.size(); ++i) {
            k_info.k_source[i] = 2.0 * PI / (pixel_to_wavelength_map[i] * 1e-9);
        }
        if (!k_info.k_source.empty() && k_info.k_source.front() < k_info.k_source.back()) {
        }
        k_info.k_max_target = k_info.k_source.front();
        k_info.k_min_target = k_info.k_source.back();
    }
    k_info.delta_k = (k_info.k_max_target - k_info.k_min_target) / (FFT_SIZE - 1);
    if (k_info.k_source.empty()) {
        k_info.k_source.resize(pixel_to_wavelength_map.size());
        for (size_t i = 0; i < pixel_to_wavelength_map.size(); ++i) {
            k_info.k_source[i] = 2.0 * PI / (pixel_to_wavelength_map[i] * 1e-9);
        }
        if (!k_info.k_source.empty() && k_info.k_source.front() < k_info.k_source.back()) {
        }
    }
    return k_info;
}

void resample_to_linear_k_space_cpu(const KSpaceInfo& k_info, const std::vector<double>& intensities_source, std::vector<double>& intensities_resampled) {
    std::vector<double> intensities_local = intensities_source;
    if (!k_info.k_source.empty() && k_info.k_source.front() < k_info.k_source.back()) {
    }
    intensities_resampled.assign(FFT_SIZE, 0.0);
    size_t src_idx = 0;
    for (int i = 0; i < FFT_SIZE; ++i) {
        double target_k = k_info.k_max_target - (double)i * k_info.delta_k;
        while (src_idx + 1 < k_info.k_source.size() && target_k < k_info.k_source[src_idx + 1]) {
            src_idx++;
        }
        if (src_idx + 1 >= k_info.k_source.size()) {
            intensities_resampled[i] = intensities_local.back();
        }
        else {
            const double& k1 = k_info.k_source[src_idx];
            const double& k2 = k_info.k_source[src_idx + 1];
            const double& I1 = intensities_local[src_idx];
            const double& I2 = intensities_local[src_idx + 1];
            if (std::abs(k2 - k1) < 1e-12) {
                intensities_resampled[i] = I1;
            }
            else {
                double t = (target_k - k1) / (k2 - k1);
                intensities_resampled[i] = I1 + t * (I2 - I1);
            }
        }
    }
}

void apply_hanning_window(std::vector<double>& data) {
    size_t N = data.size();
    if (N == 0) return;
    for (size_t i = 0; i < N; ++i) {
        data[i] *= 0.5 * (1.0 - std::cos(2.0 * PI * i / (N - 1)));
    }
}

std::vector<double> load_csv_data(const std::string& filepath) {
    std::vector<double> data_values;
    std::ifstream file(filepath);
    if (!file.is_open()) throw std::runtime_error("Cannot open CSV file: " + filepath);
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        try { data_values.push_back(std::stod(line)); }
        catch (const std::invalid_argument&) {}
    }
    return data_values;
}

void save_volume_data_as_8bit(const std::string& filepath, const std::vector<float>& volume_data, int width, int height, int depth) {
    std::ofstream file(filepath, std::ios::binary);
    if (!file) { throw std::runtime_error("Cannot open volume file for writing: " + filepath); }
    if (volume_data.empty()) return;
    float min_val = volume_data[0];
    float max_val = volume_data[0];
    for (const auto& val : volume_data) {
        if (val < min_val) min_val = val;
        if (val > max_val) max_val = val;
    }
    float range = max_val - min_val;
    if (range < 1e-6f) range = 1.0f;
    std::vector<uchar> volume_data_8bit(volume_data.size());
#pragma omp parallel for
    for (long long i = 0; i < (long long)volume_data.size(); ++i) {
        float normalized = (volume_data[i] - min_val) / range;
        volume_data_8bit[i] = static_cast<uchar>(std::round(std::max(0.0f, std::min(255.0f, normalized * 255.0f))));
    }
    file.write(reinterpret_cast<const char*>(volume_data_8bit.data()), volume_data_8bit.size());
    file.close();
    std::cout << "\nVolume data saved to: " << filepath << std::endl;
}

void truncate_volume(const std::vector<float>& source_volume, std::vector<float>& dest_volume, int width, int src_depth, int num_slices, int dest_depth) {
    size_t dest_slice_size = (size_t)width * dest_depth;
    size_t src_slice_size = (size_t)width * src_depth;
#pragma omp parallel for
    for (int i = 0; i < num_slices; ++i) {
        const float* src_slice_ptr = source_volume.data() + (size_t)i * src_slice_size;
        float* dest_slice_ptr = dest_volume.data() + (size_t)i * dest_slice_size;
        int height_to_copy = std::min(src_depth, dest_depth);
        size_t bytes_to_copy = (size_t)width * height_to_copy * sizeof(float);
        std::memcpy(dest_slice_ptr, src_slice_ptr, bytes_to_copy);
    }
}

void remove_dc_rolling_average(std::vector<double>& data, int window_size) {
    if (data.empty() || window_size <= 1) return;
    int half_window = window_size / 2;
    std::vector<double> original_data = data;
    size_t n = data.size();
    for (size_t i = 0; i < n; ++i) {
        int start = std::max(0, (int)i - half_window);
        int end = std::min((int)n - 1, (int)i + half_window);
        double sum = 0.0;
        for (int j = start; j <= end; ++j) {
            sum += original_data[j];
        }
        double local_mean = sum / (end - start + 1);
        data[i] -= local_mean;
    }
}

//std::vector<float> load_and_process_background_raw(const std::string& filepath, const KSpaceInfo& k_info, const ProcessingOptions& options, const ProcessingParameters& params) {
//    std::cout << "Loading and processing background RAW file: " << filepath << std::endl;
//    std::ifstream inFile(filepath, std::ios::binary);
//    if (!inFile) {
//        throw std::runtime_error("Cannot open background RAW file: " + filepath);
//    }
//    std::vector<ui16> raw_bscan_data((size_t)X_SCAN_POINTS_N * ORIGINAL_IMAGE_X_LENGTH);
//    inFile.read(reinterpret_cast<char*>(raw_bscan_data.data()), raw_bscan_data.size() * sizeof(ui16));
//    inFile.close();
//    fftw_complex* fftw_in = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * FFT_SIZE);
//    fftw_complex* fftw_out = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * FFT_SIZE);
//    fftw_plan plan = fftw_plan_dft_1d(FFT_SIZE, fftw_in, fftw_out, FFTW_FORWARD, FFTW_ESTIMATE);
//    const int width = X_SCAN_POINTS_N;
//    const int depth = FFT_SIZE / 2;
//    std::vector<float> processed_background(width * depth);
//    for (int ix = 0; ix < width; ++ix) {
//        std::vector<double> intensity_lambda_space(ORIGINAL_IMAGE_X_LENGTH);
//        for (int k = 0; k < ORIGINAL_IMAGE_X_LENGTH; ++k) {
//            intensity_lambda_space[k] = raw_bscan_data[(size_t)ix * ORIGINAL_IMAGE_X_LENGTH + k];
//        }
//        if (options.step2_RemoveDC_Interferogram) {
//            double mean = std::accumulate(intensity_lambda_space.begin(), intensity_lambda_space.end(), 0.0) / intensity_lambda_space.size();
//            for (auto& val : intensity_lambda_space) val -= mean;
//        }
//        std::vector<double> resampled_k_space(FFT_SIZE);
//        resample_to_linear_k_space_cpu(k_info, intensity_lambda_space, resampled_k_space);
//        if (options.step6_ApplyWindowing) {
//            apply_hanning_window(resampled_k_space);
//        }
//        for (size_t i = 0; i < FFT_SIZE; ++i) {
//            fftw_in[i][0] = resampled_k_space[i];
//            fftw_in[i][1] = 0.0;
//        }
//        fftw_execute(plan);
//        for (int y = 0; y < depth; ++y) {
//            double re = fftw_out[y][0];
//            double im = fftw_out[y][1];
//            float magnitude = static_cast<float>(std::sqrt(re * re + im * im));
//            float final_value = magnitude;
//            if (options.step10_ApplyLogScale) {
//                final_value = 20.0f * log10f(1.0f + magnitude);
//            }
//            processed_background[y * width + ix] = final_value;
//        }
//    }
//    fftw_destroy_plan(plan);
//    fftw_free(fftw_in);
//    fftw_free(fftw_out);
//    std::cout << "Background processing complete." << std::endl;
//    return processed_background;
//}
//
//void subtract_background_image(float* bscan_ptr, const float* background_ptr, size_t num_elements) {
//    if (!bscan_ptr || !background_ptr) return;
//    for (size_t i = 0; i < num_elements; ++i) {
//        bscan_ptr[i] = std::max(0.0f, bscan_ptr[i] - background_ptr[i]);
//    }
//}

std::vector<float> load_processed_background(const std::string& filepath, size_t expected_elements) {
    std::ifstream inFile(filepath, std::ios::binary);
    if (!inFile) {
        throw std::runtime_error("Cannot open pre-processed background file: " + filepath);
    }

    inFile.seekg(0, std::ios::end);
    size_t file_size_bytes = inFile.tellg();
    inFile.seekg(0, std::ios::beg);
    size_t num_elements = file_size_bytes / sizeof(float);

    if (num_elements != expected_elements) {
        char error_msg[256];
        sprintf_s(error_msg, sizeof(error_msg), "Background file '%s' size mismatch. Expected %zu elements, but file has %zu elements.", filepath.c_str(), expected_elements, num_elements);
        throw std::runtime_error(error_msg);
    }

    std::vector<float> background_data(num_elements);
    inFile.read(reinterpret_cast<char*>(background_data.data()), file_size_bytes);

    std::cout << "  - Background loaded from: " << filepath << std::endl;
    return background_data;
}

// ★ 배경을 빼주는 함수
void subtract_background_image(float* bscan_ptr, const float* background_ptr, size_t num_elements, float scale) {
    if (!bscan_ptr || !background_ptr) return;
    for (size_t i = 0; i < num_elements; ++i) {
        // 배경에 scale 값을 곱한 후 빼줍니다.
        bscan_ptr[i] = std::max(0.0f, bscan_ptr[i] - (background_ptr[i] * scale));
    }
}



//void apply_thresholding(float* image_ptr, size_t num_elements, float threshold_ratio) {
//    if (!image_ptr || num_elements == 0 || threshold_ratio <= 0.0f) return;
//    float max_val = 0.0f;
//    if (num_elements > 0) {
//        max_val = *std::max_element(image_ptr, image_ptr + num_elements);
//    }
//    float threshold = max_val * threshold_ratio;
//    for (size_t i = 0; i < num_elements; ++i) {
//        if (image_ptr[i] < threshold) { image_ptr[i] = 0.0f; }
//    }
//}
void apply_thresholding(float* image_ptr, int width, int height, float percentile) {
    if (!image_ptr || width == 0 || height == 0) return;

    size_t num_elements = (size_t)width * height;

   
    std::vector<float> non_zero_pixels;
    non_zero_pixels.reserve(num_elements);
    for (size_t i = 0; i < num_elements; ++i) {
        if (image_ptr[i] > 1e-6f) { 
            non_zero_pixels.push_back(image_ptr[i]);
        }
    }

    if (non_zero_pixels.empty()) {
        return; 
    }

   
    std::sort(non_zero_pixels.begin(), non_zero_pixels.end());

    
    size_t threshold_index = static_cast<size_t>((percentile / 100.0f) * non_zero_pixels.size());
    if (threshold_index >= non_zero_pixels.size()) {
        threshold_index = non_zero_pixels.size() - 1;
    }
    float threshold = non_zero_pixels[threshold_index];

    
#pragma omp parallel for
    for (long long i = 0; i < (long long)num_elements; ++i) {
        if (image_ptr[i] < threshold) {
            image_ptr[i] = 0.0f;
        }
    }
}

void apply_gaussian_spectral_shaping(std::vector<double>& spectrum, double center_pixel, double fwhm_pixel) {
    if (spectrum.empty()) return;

    size_t n_pixels = spectrum.size();

   
    double sigma = fwhm_pixel / (2.0 * std::sqrt(2.0 * std::log(2.0)));
    std::vector<double> gaussian_filter(n_pixels);
    for (size_t i = 0; i < n_pixels; ++i) {
        gaussian_filter[i] = std::exp(-((i - center_pixel) * (i - center_pixel)) / (2.0 * sigma * sigma));
    }

    
    for (size_t i = 0; i < n_pixels; ++i) {
        spectrum[i] *= gaussian_filter[i];
    }
}


void apply_morphological_opening(float* image_ptr, int width, int height, int kernel_size) {
    if (!image_ptr || kernel_size % 2 == 0) return;

    int half_kernel = kernel_size / 2;
    size_t num_elements = (size_t)width * height;
    std::vector<float> temp_image(num_elements);

   
#pragma omp parallel for
    for (int y = half_kernel; y < height - half_kernel; ++y) {
        for (int x = half_kernel; x < width - half_kernel; ++x) {
            float min_val = 3.4e38f; 
            for (int ky = -half_kernel; ky <= half_kernel; ++ky) {
                for (int kx = -half_kernel; kx <= half_kernel; ++kx) {
                    min_val = std::min(min_val, image_ptr[(y + ky) * width + (x + kx)]);
                }
            }
            temp_image[y * width + x] = min_val;
        }
    }

    
#pragma omp parallel for
    for (int y = half_kernel; y < height - half_kernel; ++y) {
        for (int x = half_kernel; x < width - half_kernel; ++x) {
            float max_val = -3.4e38f; 
            for (int ky = -half_kernel; ky <= half_kernel; ++ky) {
                for (int kx = -half_kernel; kx <= half_kernel; ++kx) {
                    max_val = std::max(max_val, temp_image[(y + ky) * width + (x + kx)]);
                }
            }
            image_ptr[y * width + x] = max_val;
        }
    }
}

void correct_sinusoidal_scan(float* bscan_ptr, int width, int height) {
    if (!bscan_ptr) return;
    std::vector<float> corrected_row(width);
    double half_width = static_cast<double>(width) / 2.0;
    for (int y = 0; y < height; ++y) {
        float* row_ptr = bscan_ptr + (size_t)y * width;
        for (int x_out = 0; x_out < width; ++x_out) {
            double u = (static_cast<double>(x_out) - half_width) / half_width;
            double v = std::asin(u) / (PI / 2.0);
            double x_in = (v + 1.0) * half_width;
            int x_floor = static_cast<int>(x_in);
            double w = x_in - x_floor;
            if (x_floor >= 0 && x_floor + 1 < width) {
                float val1 = row_ptr[x_floor];
                float val2 = row_ptr[x_floor + 1];
                corrected_row[x_out] = val1 * (1.0f - static_cast<float>(w)) + val2 * static_cast<float>(w);
            }
            else if (x_floor >= 0 && x_floor < width) {
                corrected_row[x_out] = row_ptr[x_floor];
            }
        }
        std::copy(corrected_row.begin(), corrected_row.end(), row_ptr);
    }
}



void apply_fft_filter(float* bscan_ptr, int width, int height, fftwf_plan plan_forward, fftwf_plan plan_backward) {
    if (!bscan_ptr || width == 0 || height == 0 || !plan_forward || !plan_backward) return;

    fftwf_complex* fft_in_out = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * width * height);
    if (!fft_in_out) {
        std::cerr << "Warning: fftwf_malloc failed in apply_fft_filter. Skipping." << std::endl;
        return;
    }

    for (int i = 0; i < width * height; ++i) {
        fft_in_out[i][0] = bscan_ptr[i];
        fft_in_out[i][1] = 0.0f;
    }

    fftwf_execute_dft(plan_forward, fft_in_out, fft_in_out);

    int cy = height / 2;
    int cx = width / 2;
    int mask_thickness = 2;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int shifted_y = (y + cy) % height;
            int shifted_x = (x + cx) % width;

            if ((std::abs(y - cy) > mask_thickness && std::abs(x - cx) <= mask_thickness) ||
                (std::abs(x - cx) > mask_thickness && std::abs(y - cy) <= mask_thickness))
            {
                int idx = shifted_y * width + shifted_x;
                fft_in_out[idx][0] *= 0.01f;
                fft_in_out[idx][1] *= 0.01f;
            }
        }
    }

    fftwf_execute_dft(plan_backward, fft_in_out, fft_in_out);

    float norm_factor = 1.0f / (width * height);
    for (int i = 0; i < width * height; ++i) {
        float val = fft_in_out[i][0] * norm_factor;
        bscan_ptr[i] = std::max(0.0f, val);
    }
    fftwf_free(fft_in_out);
}

void apply_nlm_filter(float* bscan_ptr, int width, int height, int patch_size, int search_window, double h) {
    if (!bscan_ptr || patch_size % 2 == 0 || search_window % 2 == 0) return;

    std::vector<float> filtered_image(width * height);
    int patch_radius = patch_size / 2;
    int search_radius = search_window / 2;
    int border = patch_radius + search_radius;
    double h_sq = h * h;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (y < border || y >= height - border || x < border || x >= width - border) {
                filtered_image[y * width + x] = bscan_ptr[y * width + x];
            }
        }
    }

#pragma omp parallel for collapse(2)
    for (int y = border; y < height - border; ++y) {
        for (int x = border; x < width - border; ++x) {
            double total_weight = 0.0;
            double weighted_sum = 0.0;
            for (int sy = -search_radius; sy <= search_radius; ++sy) {
                for (int sx = -search_radius; sx <= search_radius; ++sx) {
                    int neighbor_y = y + sy;
                    int neighbor_x = x + sx;
                    double ssd = 0.0;
                    for (int py = -patch_radius; py <= patch_radius; ++py) {
                        for (int px = -patch_radius; px <= patch_radius; ++px) {
                            float p_pixel = bscan_ptr[(y + py) * width + (x + px)];
                            float q_pixel = bscan_ptr[(neighbor_y + py) * width + (neighbor_x + px)];
                            double diff = p_pixel - q_pixel;
                            ssd += diff * diff;
                        }
                    }
                    double weight = std::exp(-ssd / h_sq);
                    total_weight += weight;
                    weighted_sum += weight * bscan_ptr[neighbor_y * width + neighbor_x];
                }
            }
            if (total_weight > 1e-9) {
                filtered_image[y * width + x] = static_cast<float>(weighted_sum / total_weight);
            }
            else {
                filtered_image[y * width + x] = bscan_ptr[y * width + x];
            }
        }
    }
    std::copy(filtered_image.begin(), filtered_image.end(), bscan_ptr);
}

void flip_bscan_horizontally(float* bscan_ptr, int width, int height) {
    if (!bscan_ptr || width == 0 || height == 0) return;
#pragma omp parallel for
    for (int y = 0; y < height; ++y) {
        float* row_ptr = bscan_ptr + (size_t)y * width;
        std::reverse(row_ptr, row_ptr + width);
    }
}

void apply_histogram_equalization(float* bscan_ptr, int width, int height) {
    if (!bscan_ptr || width == 0 || height == 0) return;
    size_t num_elements = (size_t)width * height;
    float min_val = bscan_ptr[0];
    float max_val = bscan_ptr[0];
    for (size_t i = 1; i < num_elements; ++i) {
        if (bscan_ptr[i] < min_val) min_val = bscan_ptr[i];
        if (bscan_ptr[i] > max_val) max_val = bscan_ptr[i];
    }
    float range = max_val - min_val;
    if (range < 1e-6f) return;
    const int num_bins = 256;
    std::vector<long> histogram(num_bins, 0);
    for (size_t i = 0; i < num_elements; ++i) {
        int bin = static_cast<int>(((bscan_ptr[i] - min_val) / range) * (num_bins - 1));
        histogram[bin]++;
    }
    std::vector<long> cdf(num_bins, 0);
    cdf[0] = histogram[0];
    for (int i = 1; i < num_bins; i++) {
        cdf[i] = cdf[i - 1] + histogram[i];
    }
    long cdf_min = 0;
    for (int i = 0; i < num_bins; ++i) {
        if (cdf[i] > 0) {
            cdf_min = cdf[i];
            break;
        }
    }
    float scale_factor = (max_val - min_val) / (float)(num_elements - cdf_min);
#pragma omp parallel for
    for (long long i = 0; i < (long long)num_elements; ++i) {
        int bin = static_cast<int>(((bscan_ptr[i] - min_val) / range) * (num_bins - 1));
        bscan_ptr[i] = min_val + (float)(cdf[bin] - cdf_min) * scale_factor;
    }
}

void flatten_bscan(float* bscan_ptr, int width, int height) {
    if (!bscan_ptr || width == 0 || height == 0) return;
    std::vector<int> surface_indices(width);
    for (int x = 0; x < width; ++x) {
        float max_val = -1.0f;
        int max_idx = 0;
        for (int y = 0; y < height * 1 / 2; ++y) {
            float current_val = bscan_ptr[y * width + x];
            if (current_val > max_val) {
                max_val = current_val;
                max_idx = y;
            }
        }
        surface_indices[x] = max_idx;
    }
    int reference_level = surface_indices[width / 2];
    std::vector<float> temp_column(height);
    for (int x = 0; x < width; ++x) {
        int shift = reference_level - surface_indices[x];
        for (int y = 0; y < height; ++y) {
            temp_column[y] = bscan_ptr[y * width + x];
        }
        for (int y = 0; y < height; ++y) {
            int source_y = y - shift;
            if (source_y >= 0 && source_y < height) {
                bscan_ptr[y * width + x] = temp_column[source_y];
            }
            else {
                bscan_ptr[y * width + x] = 0.0f;
            }
        }
    }
}

void reverse_a_scans_in_bscan(float* bscan_ptr, int width, int height) {
    if (!bscan_ptr || width == 0 || height == 0) return;
#pragma omp parallel for
    for (int x = 0; x < width; ++x) {
        std::vector<float> temp_ascan(height);
        for (int y = 0; y < height; ++y) {
            temp_ascan[y] = bscan_ptr[y * width + x];
        }
        std::reverse(temp_ascan.begin(), temp_ascan.end());
        for (int y = 0; y < height; ++y) {
            bscan_ptr[y * width + x] = temp_ascan[y];
        }
    }
}

std::vector<float> calculate_global_avg_a_scan(const std::vector<float>& volume_data, int width, int height, int depth) {
    std::vector<double> avg_profile_double(height, 0.0);
    long long total_a_scans = (long long)width * depth;
    for (int y = 0; y < height; ++y) {
        double row_sum = 0.0;
#pragma omp parallel for reduction(+:row_sum)
        for (int i = 0; i < depth; ++i) {
            for (int j = 0; j < width; ++j) {
                row_sum += volume_data[(size_t)i * width * height + (size_t)y * width + j];
            }
        }
        avg_profile_double[y] = row_sum / total_a_scans;
    }
    std::vector<float> avg_profile_float(height);
    for (int i = 0; i < height; ++i) {
        avg_profile_float[i] = static_cast<float>(avg_profile_double[i]);
    }
    std::cout << "  - Global average A-scan profile calculated." << std::endl;
    return avg_profile_float;
}

void remove_fixed_pattern_noise_global(float* bscan_ptr, int width, int height, const std::vector<float>& global_avg_profile) {
    if (!bscan_ptr || global_avg_profile.size() != height) return;
#pragma omp parallel for
    for (int y = 0; y < height; ++y) {
        float* row_ptr = bscan_ptr + (size_t)y * width;
        float noise_level = global_avg_profile[y]; 
        for (int x = 0; x < width; ++x) {
            row_ptr[x] = std::max(0.0f, row_ptr[x] - noise_level);
        }
    }
}