#pragma once // 헤더 파일 중복 포함 방지

#include <vector>
#include <string>

// ==================================================================================
// >> 모든 공통 정의의 "선언"을 담는 마스터 헤더 <<
// ==================================================================================

// --- 공통 타입 정의 ---
using ui16 = unsigned short;
using uchar = unsigned char;

// --- 숫자 상수 (constexpr) ---
constexpr int ORIGINAL_IMAGE_X_LENGTH = 1920;
constexpr int FFT_SIZE = 1920;
constexpr int Y_SCAN_POINTS_N = 2192;
constexpr int X_SCAN_POINTS_N = 2180;
constexpr int OUTPUT_BMP_HEIGHT = 960; // 960
constexpr double PI = 3.14159265358979323846;
constexpr int Y_STEPS_PER_CHANNEL = 137;
constexpr int NUM_CHANNELS = 16;


// --- 사용자 지정 파장 범위 설정 ---
constexpr bool USE_CUSTOM_WAVELENGTH_RANGE = false;
constexpr double CUSTOM_WAVELENGTH_START = 805.0;
constexpr double CUSTOM_WAVELENGTH_END = 865.0;

// --- 문자열 상수 선언 (extern) ---
extern const std::string raw_data_path;
extern const std::string calib_file_path;
//extern const std::string BACKGROUND_RAW_PATH;
extern const std::string PROCESSED_BACKGROUND_PATH_TEMPLATE;

extern const std::string VOLUME_OUTPUT_PATH;
extern const std::string correction_factors_path;

// --- 공통 구조체 정의 ---
struct KSpaceInfo {
    std::vector<double> k_source;
    double k_max_target, k_min_target, delta_k;
};

struct ProcessingOptions {

    bool step0_ApplySpectralShaping;
    bool step1_ApplyIntensityCorrection;
    bool step2_RemoveDC_Interferogram, step5_CompensateDispersion, step6_ApplyWindowing;
    bool step8_RemoveFixedPatternNoise, step10_ApplyLogScale, step11_CorrectBackwardScan, step12_CorrectSinusoidalScan, step13_SubtractBackgroundImage;
    bool step14_FlattenImage, step15_ReverseAScan;
    bool apply_fft_filter;
    bool apply_nlm_filter;
    bool apply_thresholding, apply_histogram_equalization;
    bool auto_compensate_dispersion;
    bool apply_morphological_opening;

};

struct ProcessingParameters {
    double dispersion_coeff_2nd, dispersion_coeff_3rd;
    int nlm_patch_size;
    int nlm_search_window;
    double nlm_h;
    //float threshold_ratio;
    float threshold_percentile; // 0.0 ~ 100.0 사이의 값
    int morphological_kernel_size; // ★ 추가 (예: 3, 5 등 홀수)
    int dc_rolling_window_size;
    double shaping_gaussian_center_pixel; // 가우시안 필터의 중심 픽셀 위치
    double shaping_gaussian_fwhm_pixel;   // 가우시안 필터의 폭 (FWHM, 픽셀 단위)
    float background_subtraction_scale; // ★ 추가 (0.0 ~ 1.0 사이의 값)

};

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus


// --- CUDA 관련 함수 선언부 ---
void InitCUDA();
void CleanupCUDA();
void ProcessVolumeOnGPU(
    const std::vector<float>& h_resampled_volume,
    std::vector<float>& h_processed_volume,
    const ProcessingOptions& options,
    const ProcessingParameters& params,
    const KSpaceInfo& k_info);
void find_optimal_dispersion_gpu_wrapper(
    const std::string& raw_data_path,
    const KSpaceInfo& k_info,
    ProcessingParameters& params);

#ifdef __cplusplus
}
#endif // __cplusplus