// Local copy of the examples/common generation-params JSON request parser,
// trimmed to image generation only (no audio/video fields or keys) and renamed
// with the Akvis prefix. Kept self-contained so akvis-server does not depend on
// examples/common.
#ifndef __AKVIS_VENDOR_GEN_PARAMS_H__
#define __AKVIS_VENDOR_GEN_PARAMS_H__

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "resource_owners.hpp"
#include "stable-diffusion.h"

// From examples/common/options.h.
struct AkvisTilingParams {
    std::optional<bool> enabled;
    std::optional<bool> temporal_tiling;
    std::optional<int> tile_size_w;
    std::optional<int> tile_size_h;
    std::optional<float> target_overlap;
    std::optional<float> rel_size_w;
    std::optional<float> rel_size_h;
    const char* extra_tiling_args = nullptr;
};

struct AkvisSLGParams {
    std::optional<float> layer_start;
    std::optional<float> layer_end;
    std::optional<float> scale;
};

struct AkvisGuidanceParams {
    std::optional<float> txt_cfg;
    std::optional<float> img_cfg;
    std::optional<float> distilled_guidance;
    AkvisSLGParams slg;
};

struct AkvisSampleParams {
    AkvisGuidanceParams guidance;
    std::optional<std::string> scheduler;
    std::optional<std::string> sample_method;
    std::optional<int> sample_steps;
    std::optional<float> eta;
    std::optional<int> shifted_timestep;
    std::optional<float> flow_shift;
};

struct AkvisCacheParams {
    std::optional<std::string> mode;
    std::optional<float> reuse_threshold;
    std::optional<float> start_percent;
    std::optional<float> end_percent;
    std::optional<float> error_decay_rate;
    std::optional<bool> use_relative_threshold;
    std::optional<bool> reset_error_on_compute;
    std::optional<int> Fn_compute_blocks;
    std::optional<int> Bn_compute_blocks;
    std::optional<float> residual_diff_threshold;
    std::optional<int> max_warmup_steps;
    std::optional<int> max_cached_steps;
    std::optional<int> max_continuous_cached_steps;
    std::optional<int> taylorseer_n_derivatives;
    std::optional<int> taylorseer_skip_interval;
    const char* scm_mask = nullptr;
    std::optional<bool> scm_policy_dynamic;
    std::optional<float> spectrum_w;
    std::optional<int> spectrum_m;
    std::optional<float> spectrum_lam;
    std::optional<int> spectrum_window_size;
    std::optional<float> spectrum_flex_window;
    std::optional<int> spectrum_warmup_steps;
    std::optional<float> spectrum_stop_percent;
};

struct AkvisGenerationParams {
    // User-facing input fields.
    std::string prompt;
    std::string negative_prompt;
    std::string ad_model_path;
    std::string ad_prompt;
    std::string ad_negative_prompt;
    std::string extra_ad_args;
    std::optional<int> clip_skip;
    std::optional<int> width;
    std::optional<int> height;
    std::optional<int> batch_count;
    std::optional<int> qwen_image_layers;
    std::optional<int64_t> seed;
    std::optional<float> strength;
    std::optional<float> control_strength;
    std::optional<float> ip_adapter_strength;
    bool embed_image_metadata = true;

    std::string init_image_path;
    std::string end_image_path;
    std::string mask_image_path;
    std::string control_image_path;
    std::optional<std::string> control_type;
    std::vector<std::string> ref_image_paths;

    AkvisSampleParams sample_params;
    AkvisSampleParams high_noise_sample_params;
    std::string extra_sample_args;
    std::string high_noise_extra_sample_args;
    std::optional<std::vector<int>> skip_layers;
    std::optional<std::vector<int>> high_noise_skip_layers;

    std::optional<std::vector<float>> custom_sigmas;

    std::string cache_mode;
    std::string cache_option;
    std::string scm_mask;
    std::optional<bool> scm_policy_dynamic;
    AkvisCacheParams cache_params{};

    std::optional<float> moe_boundary;

    AkvisTilingParams vae_tiling_params;
    std::string extra_tiling_args;

    int upscale_repeats = 1;
    std::optional<int> upscale_tile_size;

    bool circular = false;
    std::optional<bool> circular_x;
    std::optional<bool> circular_y;

    std::optional<bool> hires_enabled;
    std::optional<std::string> hires_upscaler;
    std::string hires_upscaler_model_path;
    std::optional<float> hires_scale;
    std::optional<int> hires_width;
    std::optional<int> hires_height;
    std::optional<int> hires_steps;
    std::optional<float> hires_denoising_strength;
    std::optional<int> hires_upscale_tile_size;
    std::optional<std::vector<float>> hires_custom_sigmas;

    std::map<std::string, float> lora_map;
    std::map<std::string, float> high_noise_lora_map;

    // Derived and normalized fields.
    std::string prompt_with_lora;  // for metadata record only
    std::vector<sd_lora_t> lora_vec;
    std::string resolved_hires_upscaler;

    // Owned execution payload.
    AkvisImageOwner init_image;
    AkvisImageOwner end_image;
    std::vector<AkvisImageOwner> ref_images;
    std::map<std::string, AkvisImageOwner> prompt_images;
    AkvisImageOwner mask_image;
    AkvisImageOwner control_image;
    AkvisImageOwner ip_adapter_image;

    // Media views used while populating the opaque options.
    std::vector<AkvisImage> ref_image_views;

    AkvisGenerationParams();
    bool from_json_str(const std::string& json_str,
                       const std::function<std::string(const std::string&)>& lora_path_resolver = {});
    bool parse_prompt_images_json(const std::string& json_str);
};

#endif  // __AKVIS_VENDOR_GEN_PARAMS_H__