#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>
#include <future>

#include <json.hpp>
#include "common/common.h"
#include "common/resource_owners.hpp"
#include "stable-diffusion.h"

namespace httplib { struct Request; struct Response; }

using json = nlohmann::json;

template <typename T, auto fn>
using c_unique_ptr = std::unique_ptr<T, decltype([](const auto ptr){ return fn(ptr); })>;

template <typename T, auto fn>
using c_shared_ptr = std::shared_ptr<T, decltype([](const auto ptr) { return fn(ptr); })>;

using dgl_ctx_ptr = c_unique_ptr<sd_dgl_ctx_t, sd_dgl_ctx_free>;

struct AkvisServerParams {
    std::string models_root_path;
    std::string listen_ip       = "127.0.0.1";
    int listen_port             = 1234;
    int completed_ttl_seconds   = 600;
    int free_after              = 0;
    sd_log_level_t log_level    = SD_LOG_INFO;
    bool normal_exit            = false;
    bool debug_req              = false;
    bool delay_init             = false;
    bool drop_context_on_switch = false;
    std::string serve_html_path;
    std::string log_path;

    bool validate();
    std::string to_string() const;
};

struct AkvisSampleParams {
    std::optional<float> txt_cfg;
    std::optional<float> img_cfg;
    std::optional<std::string> scheduler;
    std::optional<std::string> sample_method;
    std::optional<int> sample_steps;
};

struct AkvisTilingParams {
    std::optional<bool> enabled;
    std::optional<int> tile_size_w;
    std::optional<int> tile_size_h;
    std::optional<float> target_overlap;
};

struct AkvisGenerationParams {
    std::string                prompt;
    std::optional<std::string> negative_prompt;
    std::optional<int>         width;
    std::optional<int>         height;
    std::optional<int>         batch_count;
    std::optional<int64_t>     seed;
    std::optional<float>       strength;
    std::optional<float>       control_strength;
    std::optional<float>       ip_adapter_strength;
    std::optional<std::string> init_image_b64;
    std::optional<std::string> control_type;
    std::optional<std::string> control_image_b64;
    std::optional<std::string> ipa_image_b64;
//    std::optional<std::vector<std::string>> ref_images_b64;
};

class AkvisJobManager;

struct AkvisServerRuntime {
    dgl_ctx_ptr ctx;
    std::mutex ctx_mtx;
    AkvisServerParams svr_params;
    json server_config;
    std::unique_ptr<AkvisJobManager> job_mgr;

    ~AkvisServerRuntime();

    void drop_context();
    bool ensure_context();
    bool switch_workload(const std::string& name);
};


class AsyncJobManager;
class AkvisServer;

struct LoraEntry {
    std::string name;
    std::string path;
    std::string fullpath;
    std::string display_path;
    std::filesystem::path root;
};

struct UpscalerEntry {
    std::string name;
    std::string path;
    std::string fullpath;
    std::string model_name;
    int scale                = 4;
    int image_upscale_factor = 0;
    uintmax_t file_size      = 0;
    std::filesystem::file_time_type last_modified;
};

struct ServerRuntime {
    SdServer* sd_server = nullptr;
    SDCtxPtr sd_ctx;
    std::mutex* sd_ctx_mutex;
    const SDSvrParams* svr_params;
    SDContextParams* ctx_params;
    SDGenerationParams* default_gen_params;
    std::vector<LoraEntry>* lora_cache;
    std::mutex* lora_mutex;
    std::vector<UpscalerEntry>* upscaler_cache;
    std::mutex* upscaler_mutex;
    AsyncJobManager* async_job_manager;
    ServerModels* models;
};

struct ServerADetailerPass {
    std::string prompt;
    std::string negative_prompt;
    std::string extra_args;
    std::optional<int> width;
    std::optional<int> height;
    std::optional<float> strength;
    std::optional<int> clip_skip;
    bool automatic_scheduler = false;
};

struct ImgGenJobRequest {
    SDGenerationParams gen_params;
    std::string req_body; // parsing/validating moved to async_worker
    std::string id;
    std::string output_format = "png";
    int output_compression    = 100;
    std::string preview_mode  = "none";
    int preview_interval      = 1;
    bool adetailer_enabled    = true;
    std::vector<ServerADetailerPass> adetailer_passes;

    SDOptPtr to_image_opt() { return gen_params.to_image_opt(); }
};

class PromptImageCallbackGuard {
    sd_ctx_t* ctx_;
    const SDGenerationParams& params_;
    SDTensorPtr image_tensor_;

    static bool load_image(const char* source, void* data, const sd_tensor_t** image_out);

public:
    PromptImageCallbackGuard(sd_ctx_t* ctx, const SDGenerationParams& params);
    ~PromptImageCallbackGuard();
    PromptImageCallbackGuard(const PromptImageCallbackGuard&)            = delete;
    PromptImageCallbackGuard& operator=(const PromptImageCallbackGuard&) = delete;
};

constexpr int k_max_generation_dimension = 4096;
constexpr int k_max_adetailer_steps      = 100;

bool validate_server_img_gen_request(const ServerRuntime& runtime,
                                     const ImgGenJobRequest& request,
                                     std::string& error_message);

struct VidGenJobRequest {
    SDGenerationParams gen_params;
    std::string id;
    std::string output_format = "webm";
    int output_compression    = 100;
    std::string preview_mode  = "none";
    int preview_interval      = 1;

    SDOptPtr to_video_opt() { return gen_params.to_video_opt(); }
};

std::string base64_encode(const std::span<uint8_t> bytes);
std::string base64_encode(const void* data, size_t size);
std::string normalize_output_format(std::string output_format);
std::vector<std::string> supported_img_output_formats(bool allow_webp = true);
std::vector<std::string> supported_vid_output_formats();
bool assign_output_options(ImgGenJobRequest& request,
                           std::string output_format,
                           int output_compression,
                           bool allow_webp,
                           std::string& error_message);
bool assign_output_options(VidGenJobRequest& request,
                           std::string output_format,
                           int output_compression,
                           std::string& error_message);
std::string video_mime_type(const std::string& output_format);
bool runtime_supports_generation_mode(const ServerRuntime& runtime, SDMode mode);
std::string unsupported_generation_mode_error(SDMode mode);
void refresh_lora_cache(ServerRuntime& rt);
std::string get_lora_full_path(ServerRuntime& rt, const std::string& path);
void refresh_upscaler_cache(ServerRuntime& rt);
int64_t unix_timestamp_now_ms();
bool apply_server_adetailer(ServerRuntime& runtime,
                            ImgGenJobRequest& request,
                            SDImageVec& results);

std::vector<std::string> generate_and_encode(ServerRuntime& runtime, ImgGenJobRequest& request, json& output_info, std::string& error_message);

// K13 BEGIN

std::string req_id(const httplib::Request& req);
std::string as_string(const std::chrono::system_clock::time_point& t);

constexpr int default_value_length_limit = 30;
std::string short_dump(const json& a, int limit_length = default_value_length_limit);
std::string json_delta_as_string(const json& a, const json& b, int limit_length = default_value_length_limit);

// K13 END
