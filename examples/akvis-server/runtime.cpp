#include "runtime.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <regex>
#include <sstream>

#include "httplib.h"

#include "async_jobs.h"
#include "api/api.h"
#include "common/common.h"
#include "common/log.h"
#include "common/media_io.h"
#include "routes.h"
#include "Kernel/CrashReporter.h"
#include "my_server.h"

#include <map>
#include <set>

#ifdef _WIN32
#include "win32utils.h"
static constexpr wchar_t registry_key[] = L"Software\\AKVIS\\GenAI";
#else
#include <csignal>
#endif  // _WIN32

namespace fs = std::filesystem;

bool PromptImageCallbackGuard::load_image(const char* source, void* data, const sd_tensor_t** image_out) {
    auto& guard        = *static_cast<PromptImageCallbackGuard*>(data);
    const auto& params = guard.params_;
    const auto it      = params.prompt_images.find(source);
    if (it == params.prompt_images.end()) {
        LOG_ERROR("Unknown prompt image ID: %s", source);
        return false;
    }
    guard.image_tensor_ = image_tensor(it->second.get());
    *image_out          = guard.image_tensor_.get();
    return *image_out != nullptr;
}

PromptImageCallbackGuard::PromptImageCallbackGuard(sd_ctx_t* ctx, const SDGenerationParams& params)
    : ctx_(ctx), params_(params) {
    sd_set_prompt_image_callback(ctx_, load_image, this);
}

PromptImageCallbackGuard::~PromptImageCallbackGuard() {
    sd_set_prompt_image_callback(ctx_, nullptr, nullptr);
}

bool validate_server_img_gen_request(const ServerRuntime& runtime,
                                     const ImgGenJobRequest& request,
                                     std::string& error_message) {
    auto within_dimension_limit = [&](double value) {
        if (!std::isfinite(value) || value > k_max_generation_dimension) {
            error_message = "generation dimensions must not exceed " + std::to_string(k_max_generation_dimension);
            return false;
        }
        return true;
    };
    const auto& params = request.gen_params;
    if ((params.width && !within_dimension_limit(*params.width)) ||
        (params.height && !within_dimension_limit(*params.height)))
        return false;
    if (params.hires_enabled.value_or(false)) {
        if ((params.hires_width && !within_dimension_limit(*params.hires_width)) ||
            (params.hires_height && !within_dimension_limit(*params.hires_height)))
            return false;
        if (params.hires_width.value_or(0) <= 0 && params.hires_height.value_or(0) <= 0) {
            // Use the documented library defaults for this resource-policy check only.
            const float scale = params.hires_scale.value_or(2.f);
            if (!within_dimension_limit(std::round(params.width.value_or(512) * scale)) ||
                !within_dimension_limit(std::round(params.height.value_or(512) * scale)))
                return false;
        }
    }
    if (!request.adetailer_enabled || runtime.default_gen_params->ad_model_path.empty()) {
        return true;
    }
    auto pass_valid = [&](const ServerADetailerPass& pass) {
        if ((pass.width && !within_dimension_limit(*pass.width)) ||
            (pass.height && !within_dimension_limit(*pass.height))) {
            return false;
        }
        // Match the native key normalization, but leave full option parsing to ADetailer.
        auto trim = [](const std::string& text) {
            const auto first = text.find_first_not_of(" \t\r\n");
            return first == std::string::npos ? std::string() : text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
        };
        std::stringstream stream(pass.extra_args);
        std::string item;
        while (std::getline(stream, item, ',')) {
            const auto equals = item.find('=');
            if (equals == std::string::npos) {
                continue;
            }
            auto key = trim(item.substr(0, equals));
            std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (key != "inpaint_width" && key != "inpaint_height" && key != "steps") {
                continue;
            }
            const auto value  = trim(item.substr(equals + 1));
            const int minimum = key == "steps" ? 0 : 1;
            const int maximum = key == "steps" ? k_max_adetailer_steps : k_max_generation_dimension;
            try {
                size_t used      = 0;
                const int parsed = std::stoi(value, &used);
                if (used == value.size() && parsed >= minimum && parsed <= maximum) {
                    continue;
                }
            } catch (const std::exception&) {
            }
            error_message = "ADetailer " + key + " must be between " + std::to_string(minimum) + " and " + std::to_string(maximum);
            return false;
        }
        return true;
    };
    if (request.adetailer_passes.empty()) {
        ServerADetailerPass pass;
        pass.extra_args = params.extra_ad_args;
        return pass_valid(pass);
    }
    return std::all_of(request.adetailer_passes.begin(), request.adetailer_passes.end(), pass_valid);
}

bool apply_server_adetailer(ServerRuntime& runtime,
                            ImgGenJobRequest& request,
                            SDImageVec& results) {
    auto& gen_params          = request.gen_params;
    const auto& ad_model_path = runtime.default_gen_params->ad_model_path;
    if (!request.adetailer_enabled || ad_model_path.empty()) {
        return true;
    }
    std::string error_message;
    if (!validate_server_img_gen_request(runtime, request, error_message)) {
        LOG_ERROR("%s", error_message.c_str());
        return false;
    }

    std::vector<ServerADetailerPass> passes = request.adetailer_passes;
    if (passes.empty()) {
        ServerADetailerPass pass;
        pass.prompt          = gen_params.ad_prompt;
        pass.negative_prompt = gen_params.ad_negative_prompt;
        pass.extra_args      = gen_params.extra_ad_args;
        passes.push_back(std::move(pass));
    }

    ADetailerCtxPtr ad_ctx(create_sd_adetailer(ad_model_path.c_str(),
                                               runtime.ctx_params->n_threads,
                                               runtime.ctx_params->effective_backend.c_str(),
                                               runtime.ctx_params->effective_params_backend.c_str()));
    if (ad_ctx == nullptr) {
        LOG_ERROR("sd_adetailer_create failed");
        return false;
    }

    for (const auto& pass : passes) {
        for (int i = 0; i < results.count(); ++i) {
            if (results[i].data == nullptr) {
                continue;
            }
            SDOptBuilder ad_options(gen_params.to_image_opt(true).release());
            ad_options.unset("width");
            ad_options.unset("height");
            ad_options.unset("strength");
            ad_options.set_string("adetail.prompt", pass.prompt);
            ad_options.set_string("adetail.negative_prompt", pass.negative_prompt);
            ad_options.set_string("adetail.args", pass.extra_args);
            ad_options.set_int("seed", generation_seed(results.generation_info(i)));
            ad_options.set_int("width", pass.width);
            ad_options.set_int("height", pass.height);
            ad_options.set_float("strength", pass.strength);
            if (pass.clip_skip) {
                ad_options.set_int("clip_skip", pass.clip_skip);
            }
            if (pass.automatic_scheduler) {
                ad_options.set_string("sample.scheduler", "auto");
            }

            sd_result_t* detailed = nullptr;
            if (!adetail_sd_image(ad_ctx.get(),
                                  runtime.sd_ctx.get(),
                                  results[i],
                                  ad_options.finish(),
                                  &detailed) ||
                detailed == nullptr || sd_result_get_image_count(detailed) <= 0 || sd_tensor_data(sd_result_get_image(detailed, 0)) == nullptr) {
                sd_result_free(detailed);
                LOG_ERROR("ADetailer failed for image %d", i + 1);
                return false;
            }
            results.append_generation_info(i, sd_result_get_generation_info(detailed, 0), runtime.ctx_params->lora_model_dir);
            sd_image_free(&results[i]);
            results[i] = take_result_image(detailed, 0);

            sd_result_free(detailed);
        }
    }
    return true;
}

static std::string lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

static bool is_supported_model_ext(const fs::path& p) {
    auto ext = lower_ascii(p.extension().string());
    return ext == ".gguf" || ext == ".pt" || ext == ".pth" || ext == ".safetensors";
}

static constexpr char k_base64_chars[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789+/";

std::string base64_encode(const std::span<uint8_t> bytes) {
    return base64_encode(bytes.data(), bytes.size());
}

std::string base64_encode(const void* data, size_t size) {
    std::string ret;
    ret.reserve(((size + 2) / 3) * 4);
    int val           = 0;
    int valb          = -6;
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        auto c = bytes[i];
        val    = (val << 8) + c;
        valb += 8;
        while (valb >= 0) {
            ret.push_back(k_base64_chars[(val >> valb) & 0x3F]);
            valb -= 6;
        }
    }
    if (valb > -6) {
        ret.push_back(k_base64_chars[((val << 8) >> (valb + 8)) & 0x3F]);
    }
    if (auto t = ret.size() % 4) {
        ret.append(4-t, '=');
    }
    return ret;
}

std::string normalize_output_format(std::string output_format) {
    std::transform(output_format.begin(), output_format.end(), output_format.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return output_format;
}

std::vector<std::string> supported_img_output_formats(bool allow_webp) {
    std::vector<std::string> formats = {"png", "jpeg"};
#ifdef SD_USE_WEBP
    if (allow_webp) {
        formats.push_back("webp");
    }
#else
    (void)allow_webp;
#endif
    return formats;
}

std::vector<std::string> supported_vid_output_formats() {
    std::vector<std::string> formats;
#ifdef SD_USE_WEBM
    formats.push_back("webm");
#endif
#ifdef SD_USE_WEBP
    formats.push_back("webp");
#endif
    formats.push_back("avi");
    return formats;
}

static std::string valid_vid_output_formats_message() {
    const std::vector<std::string> formats = supported_vid_output_formats();

    std::string message = "invalid output_format, must be one of [";
    for (size_t i = 0; i < formats.size(); ++i) {
        if (i > 0) {
            message += ", ";
        }
        message += formats[i];
    }
    message += "]";
    return message;
}

bool assign_output_options(ImgGenJobRequest& request,
                           std::string output_format,
                           int output_compression,
                           bool allow_webp,
                           std::string& error_message) {
    request.output_format      = normalize_output_format(std::move(output_format));
    request.output_compression = std::clamp(output_compression, 0, 100);

    const std::vector<std::string> valid_formats = supported_img_output_formats(allow_webp);
    const bool valid_format                      = std::find(valid_formats.begin(),
                                                             valid_formats.end(),
                                                             request.output_format) != valid_formats.end();
    if (!valid_format) {
        error_message = "invalid output_format, must be one of [";
        for (size_t i = 0; i < valid_formats.size(); ++i) {
            if (i > 0) {
                error_message += ", ";
            }
            error_message += valid_formats[i];
        }
        error_message += "]";
        return false;
    }

    return true;
}

bool assign_output_options(VidGenJobRequest& request,
                           std::string output_format,
                           int output_compression,
                           std::string& error_message) {
    request.output_format      = normalize_output_format(std::move(output_format));
    request.output_compression = std::clamp(output_compression, 0, 100);

    if (request.output_format == "avi") {
        return true;
    }

    if (request.output_format == "webm") {
#ifdef SD_USE_WEBM
        return true;
#else
        error_message = valid_vid_output_formats_message();
        return false;
#endif
    }

    if (request.output_format == "webp") {
#ifdef SD_USE_WEBP
        return true;
#else
        error_message = valid_vid_output_formats_message();
        return false;
#endif
    }

    error_message = valid_vid_output_formats_message();
    return false;
}

std::string video_mime_type(const std::string& output_format) {
    if (output_format == "webm") {
        return "video/webm";
    }
    if (output_format == "webp") {
        return "image/webp";
    }
    return "video/x-msvideo";
}

bool runtime_supports_generation_mode(const ServerRuntime& runtime, SDMode mode) {
    runtime.sd_server->ensure_ctx();
    if (mode == VID_GEN) {
        return sd_ctx_supports_video_generation(runtime.sd_ctx.get());
    }
    if (mode == IMG_GEN) {
        return sd_ctx_supports_image_generation(runtime.sd_ctx.get());
    }
    return true;
}

std::string unsupported_generation_mode_error(SDMode mode) {
    if (mode == VID_GEN) {
        return "loaded model does not support vid_gen";
    }
    if (mode == IMG_GEN) {
        return "loaded model does not support img_gen";
    }
    return "loaded model does not support requested mode";
}

ArgOptions SDSvrParams::get_options() {
    ArgOptions options;

    options.string_options = {
        {"-l", "--listen-ip", "server listen ip (default: 127.0.0.1)", 0, &listen_ip},
        {"", "--serve-html-path", "path to HTML file to serve at root (optional)", 0, &serve_html_path},
        {"", "--models-root-path", "path to models tree", 0, &models_root_path},
        {"", "--log-path", "path to debug log", 0, &log_path},
    };

    options.int_options = {
        {"", "--listen-port", "server listen port (default: 1234)", &listen_port},
        {"", "--free-after", "free resources after N minutes (0 - disable)", &free_after},
        {"", "--max-pending-jobs",
         "maximum number of pending async jobs (default: 64)",
         &max_pending_jobs},
        {"", "--completed-ttl-seconds",
         "retention time for completed async jobs in seconds (default: 600)",
         &completed_ttl_seconds},
    };

    options.bool_options = {
        {"", "--color", "colors the logging tags according to level", true, &color},
        {"", "--debug-req", "write $TEMP/sdcpp_last_req.json on generation requests", true, &debug_req},
        {"", "--delay-init", "delay initalization until first generation", true, &delay_init},
    };

    auto on_help_arg = [&](int, const char**, int, bool& valid) {
        normal_exit = true;
        valid       = true;
        return -1;
    };

    options.manual_options = {
        {"-h", "--help", "show this help message and exit", on_help_arg},
        {"", "--model-dir", "model root; repeat to search multiple directories (default: models)",
         [this](int argc, const char** argv, int index) {
             if (++index >= argc || argv[index][0] == '\0')
                 return -1;
             model_dirs.push_back(argv_to_utf8(index, argv));
             return 1;
         }},
    };
    add_log_options(options, log_level);
    return options;
}

bool SDSvrParams::validate() {
    if (listen_ip.empty()) {
        LOG_ERROR("error: the following arguments are required: listen_ip");
        return false;
    }

    if (listen_port < 0 || listen_port > 65535) {
        LOG_ERROR("error: listen_port should be in the range [0, 65535]");
        return false;
    }

    if (max_pending_jobs <= 0) {
        LOG_ERROR("error: max_pending_jobs must be greater than 0");
        return false;
    }

    if (completed_ttl_seconds < 0) {
        LOG_ERROR("error: completed_ttl_seconds must be non-negative");
        return false;
    }

    if (!serve_html_path.empty() && !fs::exists(fs::u8path(as_u8(serve_html_path)))) {
        LOG_ERROR("error: serve_html_path file does not exist: %s", serve_html_path.c_str());
        return false;
    }
    return true;
}

bool SDSvrParams::resolve_and_validate() {
    if (!validate()) {
        return false;
    }
    return true;
}

std::string SDSvrParams::to_string() const {
    std::ostringstream oss;
    oss << "SDSvrParams {\n"
        << "  log_level: " << log_level_name(log_level) << ",\n"
        << "  listen_ip: " << listen_ip << ",\n"
        << "  listen_port: \"" << listen_port << "\",\n"
        << "  max_pending_jobs: " << max_pending_jobs << ",\n"
        << "  completed_ttl_seconds: " << completed_ttl_seconds << ",\n"
        << "  serve_html_path: \"" << serve_html_path << "\",\n"
        << "  models_root_path: \"" << models_root_path << "\",\n"
        << "}";
    return oss.str();
}

void refresh_lora_cache(ServerRuntime& rt) {
    std::vector<LoraEntry> new_cache;

    if (rt.ctx_params->lora_model_dir.empty()) {
        std::lock_guard<std::mutex> lock(*rt.lora_mutex);
        rt.lora_cache->clear();
        return;
    }

    fs::path lora_dir = rt.ctx_params->lora_model_dir;
    std::error_code ec;
    if (fs::exists(lora_dir, ec) && !ec && fs::is_directory(lora_dir, ec) && !ec) {
        try {
            auto it = fs::recursive_directory_iterator(
                lora_dir,
                fs::directory_options::skip_permission_denied,
                ec);
            auto end = fs::recursive_directory_iterator();
            while (!ec && it != end) {
                std::error_code entry_ec;
                bool is_reg = it->is_regular_file(entry_ec);
                if (entry_ec || !is_reg) {
                    it.increment(ec);
                    continue;
                }
                const fs::path& p = it->path();
                if (!is_supported_model_ext(p)) {
                    it.increment(ec);
                    continue;
                }

                LoraEntry lora_entry;
                lora_entry.name         = as_string(p.stem().u8string());
                lora_entry.fullpath     = as_string(p.u8string());
                lora_entry.display_path = lora_entry.name;
                lora_entry.root         = lora_dir;
                std::string rel         = as_string(p.lexically_relative(lora_dir).u8string());
                std::replace(rel.begin(), rel.end(), '\\', '/');
                lora_entry.path = rel;

                new_cache.push_back(std::move(lora_entry));
                it.increment(ec);
            }
        } catch (const std::exception& e) {
            LOG_WARN("error while scanning lora directory '%s': %s", lora_dir.string().c_str(), e.what());
            return;
        }
    }

    if (ec) {
        LOG_WARN("error while scanning lora directory '%s': %s", lora_dir.string().c_str(), ec.message().c_str());
        return;
    }

    std::sort(new_cache.begin(), new_cache.end(), [](const LoraEntry& a, const LoraEntry& b) {
        return a.path < b.path;
    });

    {
        std::lock_guard<std::mutex> lock(*rt.lora_mutex);
        *rt.lora_cache = std::move(new_cache);
    }
}
std::string get_lora_full_path(ServerRuntime& rt, const std::string& path) {
    std::lock_guard<std::mutex> lock(*rt.lora_mutex);
    auto it = std::find_if(rt.lora_cache->begin(), rt.lora_cache->end(),
                           [&](const LoraEntry& entry) { return entry.path == path; });
    return it != rt.lora_cache->end() ? it->fullpath : "";
}

void refresh_upscaler_cache(ServerRuntime& rt) {
    std::vector<UpscalerEntry> new_cache;
    std::vector<UpscalerEntry> previous_cache;
    {
        std::lock_guard<std::mutex> lock(*rt.upscaler_mutex);
        previous_cache = *rt.upscaler_cache;
    }

    fs::path upscaler_dir = fs::u8path(as_u8(rt.ctx_params->hires_upscalers_dir));
    std::error_code ec;
    if (fs::exists(upscaler_dir, ec) && !ec && fs::is_directory(upscaler_dir, ec) && !ec) {
        try {
            auto it = fs::directory_iterator(
                upscaler_dir,
                fs::directory_options::skip_permission_denied,
                ec);
            auto end = fs::directory_iterator();
            while (!ec && it != end) {
                std::error_code entry_ec;
                bool is_reg = it->is_regular_file(entry_ec);
                if (entry_ec || !is_reg) {
                    it.increment(ec);
                    continue;
                }
                const fs::path& p = it->path();
                if (!is_supported_model_ext(p)) {
                    it.increment(ec);
                    continue;
                }

                UpscalerEntry upscaler_entry;
                upscaler_entry.name = as_string(p.stem().u8string());
                std::error_code abs_ec;
                fs::path abs_path         = fs::absolute(p, abs_ec);
                upscaler_entry.fullpath   = as_string((abs_ec ? p : abs_path.lexically_normal()).u8string());
                upscaler_entry.model_name = "ESRGAN_4x";
                upscaler_entry.path       = as_string(p.filename().u8string());

                std::error_code size_ec;
                upscaler_entry.file_size = it->file_size(size_ec);
                if (size_ec) {
                    it.increment(ec);
                    continue;
                }

                std::error_code time_ec;
                upscaler_entry.last_modified        = it->last_write_time(time_ec);
                auto previous                       = std::find_if(previous_cache.begin(), previous_cache.end(), [&](const UpscalerEntry& cached) {
                    return cached.fullpath == upscaler_entry.fullpath &&
                           cached.file_size == upscaler_entry.file_size &&
                           (!time_ec && cached.last_modified == upscaler_entry.last_modified);
                });
                upscaler_entry.image_upscale_factor = previous != previous_cache.end()
                                                          ? previous->image_upscale_factor
                                                          : sd_upscaler_probe_scale(upscaler_entry.fullpath.c_str());
                if (upscaler_entry.image_upscale_factor > 0) {
                    upscaler_entry.scale      = upscaler_entry.image_upscale_factor;
                    upscaler_entry.model_name = "ESRGAN_" + std::to_string(upscaler_entry.scale) + "x";
                }

                new_cache.push_back(std::move(upscaler_entry));
                it.increment(ec);
            }
        } catch (const std::exception& e) {
            LOG_WARN("error while scanning upscalers directory '%s': %s", upscaler_dir.u8string().c_str(), e.what());
            return;
        }
    }

    if (ec) {
        LOG_WARN("error while scanning upscalers directory '%s': %s", upscaler_dir.u8string().c_str(), ec.message().c_str());
        return;
    }

    std::sort(new_cache.begin(), new_cache.end(), [](const UpscalerEntry& a, const UpscalerEntry& b) {
        return a.name < b.name;
    });

    {
        std::lock_guard<std::mutex> lock(*rt.upscaler_mutex);
        *rt.upscaler_cache = std::move(new_cache);
    }
}

int64_t unix_timestamp_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

static void print_usage(const char* argv0, const std::vector<ArgOptions>& options_list) {
    std::cout << version_string() << "\n";
    std::cout << "Usage: " << argv0 << " [options]\n\n";
    std::cout << "Svr Options:\n";
    options_list[0].print();
    std::cout << "\nContext Options:\n";
    options_list[1].print();
    std::cout << "\nDefault Generation Options:\n";
    options_list[2].print();
}

static void parse_args(int argc,
                       const char** argv,
                       SDSvrParams& svr_params,
                       SDContextParams& ctx_params,
                       SDGenerationParams& default_gen_params) {
    std::vector<ArgOptions> options_vec = {
        svr_params.get_options(),
        ctx_params.get_options(),
        default_gen_params.get_options(),
    };

    if (!parse_options(argc, argv, options_vec)) {
        print_usage(argv[0], options_vec);
        exit(svr_params.normal_exit ? 0 : 1);
    }

    log_level = svr_params.log_level;
    log_color = svr_params.color;

    if (ctx_params.list_devices) {
        exit(ctx_params.print_devices() ? 0 : 1);
    }

    const bool random_seed_requested = default_gen_params.seed < 0;

    bool svr_ok = svr_params.resolve_and_validate();
    bool ctx_ok = ctx_params.resolve_and_validate(ctx_params.model_path.empty() && ctx_params.diffusion_model_path.empty() ? METADATA : IMG_GEN);
    bool gen_ok = default_gen_params.resolve_and_validate(IMG_GEN, ctx_params.lora_model_dir, ctx_params.hires_upscalers_dir);

    if (!svr_ok || !ctx_ok || !gen_ok) {
        if (!svr_ok)
            LOG_ERROR("Check failed: %s", svr_params.to_string().c_str());
        if (!ctx_ok)
            LOG_ERROR("Check failed: %s", ctx_params.to_string().c_str());
        if (!gen_ok)
            LOG_ERROR("Check failed: %s", default_gen_params.to_string().c_str());
        print_usage(argv[0], options_vec);
        exit(1);
    }

    if (random_seed_requested) {
        default_gen_params.seed = -1;
    }
}

// K13 BEGIN

void sd_log_cb(enum sd_log_level_t level, const char* log, void* data) {
    SDSvrParams* svr_params = (SDSvrParams*)data;
    log_fn(level, log, svr_params->log_level, svr_params->color);
}

std::vector<std::string> generate_and_encode(ServerRuntime& runtime, ImgGenJobRequest& request, json& output_info, std::string& error_message) {
    std::vector<std::string> strings;

    LOG_DEBUG("generate image request, gen_params: %s", request.gen_params.to_string().c_str());
    SDOptPtr params = request.gen_params.to_image_opt();
    SDImageVec results;
    int num_results               = request.gen_params.batch_count.value_or(1);
    runtime.sd_server->tick_count = 0;
    {
        std::lock_guard<std::mutex> lock(*runtime.sd_ctx_mutex);
        runtime.sd_server->ensure_ctx();
        sd_result_t* generated = nullptr;
        generate_sd_image(runtime.sd_ctx.get(), params, &generated);
        results.adopt(generated, runtime.ctx_params->lora_model_dir);
        if (!results.empty() && !apply_server_adetailer(runtime, request, results)) {
            error_message = "ADetailer failed";
            return strings;
        }
        runtime.sd_server->tick_count = 0;
    }
    num_results = results.count();

    if (num_results == 0) {
        error_message = "generate_image returned no results";
    } else {
        EncodedImageFormat encoded_format = EncodedImageFormat::PNG;
        if (request.output_format == "jpeg") {
            encoded_format = EncodedImageFormat::JPEG;
        } else if (request.output_format == "webp") {
            encoded_format = EncodedImageFormat::WEBP;
        }

        for (int i = 0; i < num_results; ++i) {
            if (results[i].data == nullptr) {
                continue;
            }
            const std::string metadata = request.gen_params.embed_image_metadata
                                             ? results.generation_info(i)
                                             : "";
            auto image_bytes           = encode_image_to_vector(encoded_format,
                                                      results[i].data,
                                                      results[i].width,
                                                      results[i].height,
                                                      results[i].channel,
                                                      metadata,
                                                      request.output_compression);
            if (image_bytes.empty()) {
                LOG_ERROR("write image to mem failed");
                continue;
            }
            strings.push_back(base64_encode(image_bytes));
            output_info.push_back(json::parse(results.generation_info(i)));
        }
    }
    return strings;
}

std::string req_id(const httplib::Request& req) {
    if (req.has_header("Akvis-Request-ID"))
        return req.get_header_value("Akvis-Request-ID");
#if 1
    throw std::runtime_error("Incompleted request.");
    //return {};
#else
    static std::atomic<size_t> autonum = 0;
    return req.remote_addr + "-" + std::to_string(autonum++);
#endif
}

std::string as_string(const std::chrono::system_clock::time_point& t) {
    std::time_t tt = std::chrono::system_clock::to_time_t(t);
    char buf[32];
    strftime(buf, sizeof(buf), "%F %X", std::localtime(&tt));
    return buf;
}

static std::string shorten_string( const std::string& s, int limit_length ) {
    std::string res = s;
    if ( limit_length > 8 && s.size() > limit_length ) {
        if ( s.front() == '\"' ) {
            res.resize( limit_length );
            res[limit_length-4] = '.';
            res[limit_length-3] = '.';
            res[limit_length-2] = '.';
            res[limit_length-1] = '\"';
        }
        else {
            res.resize(limit_length);
            res[limit_length-3] = '.';
            res[limit_length-2] = '.';
            res[limit_length-1] = '.';
        }
    }
    return res;
}

std::string short_dump(const json& x, int limit_length) {
    if (x.is_primitive()) {
        return shorten_string(to_string(x), limit_length);
    }
    if (x.is_array()) {
        std::string res{"[ "};
        for (const auto& i: x) {
            res += short_dump(i, limit_length);
            res += ", ";
        }
        if (res.size() > 2) {
            res.pop_back(); // убиваем хвостовой пробел после запятой
        }
        res.back() = ']'; // запятую (или пробел после '[') меняем на скобку
        return res;
    }
    if (x.is_object()) {
        std::string res{"{ "};
        for (auto it = x.begin(); it != x.end(); ++it) {
            res.push_back('\"');
            res += it.key();
            res += "\": ";
            res += short_dump(it.value(), limit_length);
            res += ", ";
        }
        if (res.size() > 2) {
            res.pop_back();  // убиваем хвостовой пробел после запятой
        }
        res.back() = '}';  // запятую (или пробел после '[') меняем на скобку
        return res;
    }
    return std::string{"### Unexpected json type "} + std::to_string((int)x.type()) + " ###";
}

std::string json_delta_as_string(const json& a, const json& b, int limit_length) {
    std::string res;
    if (a != b) {
        if (a.type() != b.type() || a.is_primitive()) {
            return short_dump(a) + " => " + short_dump(b);
        }
        if (a.is_array()) {
            return short_dump(a) + " => " + short_dump(b);
        }
        if (a.is_object()) {
            res = "{ ";
            for (auto it = b.begin(); it != b.end(); ++it) {
                if (!a.contains(it.key())) {
                    res += "ADD \"";
                    res += it.key();
                    res += "\": ";
                    res += short_dump(it.value());
                    res += "\", ";
                }
            }
            for (auto it = a.begin(); it != a.end(); ++it) {
                if (!b.contains(it.key())) {
                    res += "DEL \"";
                    res += it.key();
                    res += "\", ";
                }
                else if (it.value() != b[it.key()]) {
                    res.push_back('\"');
                    res += it.key();
                    res += "\": ";
                    res += short_dump(it.value());
                    res += " => ";
                    res += short_dump(b[it.key()]);
                    res += ", ";
                }
            }
            if (res.size() > 2) {
                res.resize(res.size() - 1);  // убиваем хвостовой пробел после запятой
            }
            res.back() = '}';  // запятую (или пробел после '[') меняем на скобку
        }
    }
    return res;
}

// SdServer

SdServer::SdServer(int argc, const char** argv, const char* config_fn)
    : argc_(argc), argv_(argv), config_(config_fn) {
    // Preserve the CLI default while disabling cwd scans for sd-server.
    ctx_params.lora_model_dir.clear();
    sd_set_log_callback(sd_log_cb, (void*)&svr_params);
    rt.sd_server          = this;
    rt.sd_ctx             = nullptr;
    rt.sd_ctx_mutex       = &sd_mutex;
    rt.svr_params         = &svr_params;
    rt.ctx_params         = &ctx_params;
    rt.default_gen_params = &default_gen_params;
    rt.lora_cache         = &lora_cache;
    rt.lora_mutex         = &lora_mutex;
    rt.upscaler_cache     = &upscaler_cache;
    rt.upscaler_mutex     = &upscaler_mutex;
    rt.async_job_manager  = new AsyncJobManager;
    parse_config_and_args();
    async_worker          = std::thread(async_job_worker, std::ref(rt));
    LOG_DEBUG("SdServer ctor, runtime = %p, async_worker joinable: %d", &rt, (int) async_worker.joinable());
    if (instance_) {
        LOG_ERROR("SdServer - double create");
    }
    instance_ = this;
}

SdServer::~SdServer() {
    {
        std::lock_guard<std::mutex> lock(rt.async_job_manager->mutex);
        rt.async_job_manager->stop = true;
    }
    rt.async_job_manager->cv.notify_all();
    if (async_worker.joinable()) {
        async_worker.join();
    }
    drop_context();
    delete rt.async_job_manager;
    rt.async_job_manager = nullptr;
    if (log_file) {
        fclose(log_file);
        log_file = nullptr;
    }
    instance_ = nullptr;
}

void SdServer::set_akvis_defaults() {
    ctx_params.lora_apply_mode       = "at_runtime";
    ctx_params.rng_type              = "cpu";
    ctx_params.sampler_rng_type      = "cpu";
    ctx_params.enable_mmap           = true;
#ifdef __APPLE__
    // на Apple Silicon -- unified memory, нет деления на обычную и видеопамять. поэтому занимаем только на время расчета, а выгружать на CPU нельзя
    svr_params.delay_init            = true;   
    svr_params.free_after            = 10;
    ctx_params.offload_params_to_cpu = false;  
#else
    ctx_params.offload_params_to_cpu = true;
#endif
    ctx_params.flash_attn_mode       = "on";
    ctx_params.max_vram              = "-0.5";
    ctx_params.auto_fit              = false;

    svr_params.log_level = sd_log_level_t::SD_LOG_WARN;

    //default_gen_params.vae_tiling_params.enabled        = true;
    default_gen_params.vae_tiling_params.target_overlap = 0.125f;
    default_gen_params.strength                         = 1.0f;
}

#if 0
template<typename T>
static bool config(const json& j, std::string key, OptionTarget<T>& var) {
    if (key.starts_with("--")) {
        key = key.erase(0, 2);
    }
    if (j.contains(key)) {
        if constexpr (std::is_same_v<T, bool> || std::is_same_v<T, std::string> || std::is_arithmetic_v<T>) {
            var.set( j[key].get<T>() );
        } else {
            static_assert(!std::is_same_v<T,T>, "unexpected value type");
        }
        return true;
    }
    return false;
}

static bool config(const json& j, std::string key, const ManualFunction& cb) {
    if (key.starts_with("--")) {
        key = key.erase(0, 2);
    }
    if (j.contains(key)) {
        bool valid           = false;
        std::string val      = j[key];
        const char* v_argv[] = {"", key.data(), val.data()};
        if (int ret = cb((int)std::size(v_argv), v_argv, 1, valid); ret < 0) {
            LOG_ERROR("callback for manual option %s with value '%s' return %d", key.c_str(), val.c_str(), ret);
        } else if (!valid) {
            LOG_ERROR("callback for manual option %s mark value '%s' as 'not valid'", key.c_str(), val.c_str());
        }
        return true;
    }
    return false;
}
#endif

void SdServer::parse_json_config(const json& jcfg) {
    std::vector<ArgOptions> options_vec = {svr_params.get_options(), ctx_params.get_options(), default_gen_params.get_options()};
    const bool cfg_is_new = jcfg.contains("server") && jcfg["server"].is_object();
    json j = cfg_is_new ? jcfg["server"] : jcfg;

#if 1
    for (auto& it: j.items()) {
        auto key = it.key();
        if (!key.starts_with("--"))
            key.insert(0, 2, '-');
        bool found = false;
        for (auto& opts : options_vec) {
            for (auto& x : opts.bool_options) {
                if (x.long_name == key) {
                    x.target.set( it.value().get<bool>() );
                    found = true;
                    break;
                }
            }
            if (found)
                break;
            for (auto& x : opts.int_options) {
                if (x.long_name == key) {
                    x.target.set(it.value().get<int>());
                    found = true;
                    break;
                }
            }
            if (found)
                break;
            for (auto& x : opts.float_options) {
                if (x.long_name == key) {
                    x.target.set(it.value().get<float>());
                    found = true;
                    break;
                }
            }
            if (found)
                break;
            for (auto& x : opts.string_options) {
                if (x.long_name == key) {
                    x.target.set(it.value().get<std::string>());
                    found = true;
                    break;
                }
            }
            if (found)
                break;
            for (auto& x : opts.manual_options) {
                if (x.long_name == key) {
                    bool valid = false;
                    auto val   = it.value().get<std::string>();
                    const char* v_argv[] = {"", it.key().data(), val.data()};
                    if (int ret = x.cb((int)std::size(v_argv), v_argv, 1, valid); ret < 0) {
                        LOG_ERROR("callback for manual option %s with value '%s' return %d", key.c_str(), val.c_str(), ret);
                    } else if (!valid) {
                        LOG_ERROR("callback for manual option %s mark value '%s' as 'not valid'", key.c_str(), val.c_str());
                    }
                    found = true;
                    break;
                }
            }
            if (found)
                break;
        }
        if (!found)
            LOG_ERROR("Unknown config parameter \"%s\" with value %s", it.key().c_str(), it.value().dump().c_str());
    }
#else
    for (auto& opts : options_vec) {
        for (auto& x: opts.bool_options) {
            config(j, x.long_name, x.target);
        }
        for (auto& x: opts.int_options) {
            config(j, x.long_name, x.target);
        }
        for (auto& x: opts.float_options) {
            config(j, x.long_name, x.target);
        }
        for (auto& x: opts.string_options) {
            config(j, x.long_name, x.target);
        }
        for (auto& x: opts.manual_options) {
            std::string key = x.long_name;
            if (key.starts_with("--")) {
                key = key.erase(0, 2);
            }
            if (j.contains(key)) {
                bool valid = false;
                std::string val = j[key];
                const char *v_argv[] = { "", key.data(), val.data() };
                if (int ret = x.cb((int)std::size(v_argv), v_argv, 1, valid ); ret < 0) {
                    LOG_ERROR("callback for manual option %s with value '%s' return %d", key.c_str(), val.c_str(), ret );
                } else if (!valid) {
                    LOG_ERROR("callback for manual option %s mark value '%s' as 'not valid'", key.c_str(), val.c_str() );
                }
            }
        }
    }
#endif
}

void SdServer::parse_config(const char* json_filename) {
    // LOG_ERROR("Parsing config file %s", json_filename);
    if (!json_filename || !*json_filename) {
        return;
    }

    std::string text;
    {
        std::fstream f(fs::path(as_u8(json_filename)), std::ios_base::in);
        if (!f.is_open()) {
            LOG_ERROR("Error opening %s", json_filename);
            return;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        text = ss.str();
    }

    try {
        json_cfg = json::parse(text);
        parse_json_config(json_cfg);

        // запоминаем текущую модель
        current_model = json_cfg.value("default-model","");
        if (current_model.empty()) {
            if (json_cfg.contains("models") && json_cfg["models"].is_array()) {
                current_model = json_cfg["models"][0]["name"].get<std::string>();
            } else {
                current_model = "Z-Image-Turbo"; // для совместимости
            }
        }
        // парсим конфиг модели
        if (json_cfg.contains("models")) {
            if (auto j = model_json(current_model); !j.empty()) {
                parse_json_config(j);
            }
        }
    } catch (std::exception& ex) {
        LOG_ERROR("parse_config() exception caught: %s", ex.what());
        return;
    } catch (...) {
        LOG_ERROR("parse_config() - unknown exception caught");
        return;
    }
}

void SdServer::parse_config_and_args() {
    // LOG_INFO("parse_config_and_args()");
    set_akvis_defaults();
    // LOG_INFO("Set defaults");
    if (config_) {
        // LOG_INFO("config = %s", config_);
        parse_config(config_);
    }
#if defined(__APPLE__)
    else {
        svr_params.models_root_path = "/Users/Shared/AKVIS/GenAI/models";
        parse_config("/Users/Shared/AKVIS/GenAI/models/config.json");
    }
#elif defined(__linux__)
    else {
        svr_params.models_root_path = "/var/lib/AKVIS/GenAI/models";
        parse_config("/var/lib/AKVIS/GenAI/models/config.json");
    }
#elif defined(_WIN32)
    // выдергиваем models-root-path
    if (auto mr = win32_get_hklm_string(registry_key, L"models-root-path"); mr.has_value() && !mr->empty()) {
        // LOG_DEBUG("models-root-path = %s", mr.value().c_str());
        svr_params.models_root_path = mr.value();
        // LOG_INFO("svr_params.models_root_path = %s", svr_params.models_root_path.c_str());
    } else {
        // LOG_WARN("No models-root-path in registry");
    }
    // если конфиг не задан в командной строке, на винде смотрим в реестре
    // и если вдруг конфиг в реестре поменяли, то надо читать новый файл, игнорируя старый
    // поэтому config_ мы не затираем, он только для командной строки
    if (!config_) {
        if (auto s = win32_get_hklm_string(registry_key, L"config"); s.has_value()) {
            // LOG_INFO("config found in registry");
            parse_config(s.value().c_str());
        } else {
            // config в реестре не прописан. проверяем, есть ли model-root-path
            if (!svr_params.models_root_path.empty()) {
                // и если есть, то не лежит ли там config.json
                if (auto cfg = svr_params.models_root_path + "/config.json"; fs::exists(as_u8(cfg))) {
                    LOG_DEBUG("config found in model-root-path");
                    // если лежит -- парсим
                    parse_config(cfg.c_str());
                } else {
                    LOG_DEBUG("config not found at %s", cfg.c_str());
                }
            }
        }
    }
#else
#  error Unexpected platform
#endif  // _WIN32
    parse_args(argc_, argv_, svr_params, ctx_params, default_gen_params);
    //log_ = svr_params.verbose;
    log_color = svr_params.color;
    log_level = svr_params.log_level;
    LOG_INFO("log_level = %s", log_level_name(log_level));
    fix_relative_paths();
    if (!svr_params.log_path.empty()) {
        auto f = fopen(svr_params.log_path.c_str(), "a");
        if (f) {
            LOG_INFO("loggin to %s", svr_params.log_path.c_str());
            log_file = f;
        } else {
            LOG_ERROR("Error opening log file %s", svr_params.log_path.c_str());
        }
    }
    if (svr_params.model_dirs.empty() && !svr_params.models_root_path.empty()) {
        svr_params.model_dirs.push_back(svr_params.models_root_path);
    }
}

void SdServer::fix_relative_paths() {
    // fix relative paths
    fs::path mr  = as_u8(svr_params.models_root_path);
    auto fix_rel = [mr](std::string& pathname) {
        if (!pathname.empty()) {
            fs::path p{as_u8(pathname)};
            if (p.is_relative()) {
                p = mr / p;
                LOG_DEBUG("%s => %s", pathname.c_str(), p.string().c_str());
                pathname = as_string(p.u8string());
            }
        }
    };
    fix_rel(ctx_params.lora_model_dir);
    fix_rel(ctx_params.model_path);
    fix_rel(ctx_params.llm_path);
    fix_rel(ctx_params.diffusion_model_path);
    fix_rel(ctx_params.vae_path);
    fix_rel(ctx_params.esrgan_path);
    fix_rel(ctx_params.control_net_path);
    fix_rel(ctx_params.clip_vision_path);
    fix_rel(ctx_params.clip_g_path);
    fix_rel(ctx_params.clip_l_path);
    fix_rel(ctx_params.ip_adapter_path);
}

std::vector<std::string> SdServer::missing_models() const {
    std::vector<std::string> res;
    auto check = [this, &res](const std::string& fn) {
        if (!fn.empty() && !fs::exists(as_u8(fn))) {
            res.push_back(fn);
        }
    };
    check(ctx_params.model_path);
    check(ctx_params.llm_path);
    check(ctx_params.diffusion_model_path);
    check(ctx_params.vae_path);
    return res;
}

void SdServer::ensure_ctx() {
    if (!rt.sd_ctx) {
        auto t0 = std::chrono::system_clock::now();
        if (auto missing = missing_models(); !missing.empty()) {
            std::string msg = "Not loaded files:";
            for (const auto& s : missing) {
                msg += "\n";
                msg += s;
            }
            LOG_ERROR("%s", msg.c_str());
            throw std::runtime_error(msg);
        }
        SDOptPtr sd_ctx_params = ctx_params.to_context_opt();
        if (!ctx_params.model_path.empty() || !ctx_params.diffusion_model_path.empty()) {
            rt.sd_ctx.reset(create_sd_context(sd_ctx_params));
        }
        if (!rt.sd_ctx) {
            throw std::runtime_error("new_sd_ctx failed");
        }
        auto t1                                            = std::chrono::system_clock::now();
        std::chrono::duration<float, std::ratio<1, 1>> dt1 = t1 - t0;
        LOG_DEBUG("init sd_ctx: %.3f", dt1.count());
        tick_count = 0;
    }
}

void SdServer::initialize_ctx() {
    done_init();
    init_ = std::async(std::launch::async, [this]() {
        std::unique_lock lk{sd_mutex};
        try {
            ensure_ctx();
        } catch (std::exception& ex) {
            LOG_ERROR("Exception caight in ensure_ctx(): %s", ex.what());
        } catch (...) {
            LOG_ERROR("Unknown exception caight in ensure_ctx()");
        }
    });
}

void SdServer::done_init() {
    if (init_.valid()) {
        init_.get();
    }
}

void SdServer::drop_context() {
    done_init();
    std::unique_lock lk{sd_mutex};
    rt.sd_ctx.reset(nullptr);
}

void SdServer::stop(bool restart) {
    reloading = restart;
    svr.stop();
}

int SdServer::guess_upscale_factor() const {
    if (ctx_params.esrgan_path.empty()) {
        return 1;
    }
    bool x2 = (ctx_params.esrgan_path.find("x2") != std::string::npos ||
               ctx_params.esrgan_path.find("X2") != std::string::npos ||
               ctx_params.esrgan_path.find("2x") != std::string::npos ||
               ctx_params.esrgan_path.find("2X") != std::string::npos);
    bool x4 = (ctx_params.esrgan_path.find("x4") != std::string::npos ||
               ctx_params.esrgan_path.find("X4") != std::string::npos ||
               ctx_params.esrgan_path.find("4x") != std::string::npos ||
               ctx_params.esrgan_path.find("4X") != std::string::npos);
    // почти всегда x4, но есть несколько x2 -- надеемся на "подходящее имя"
    if (x2 && !x4) {
        return 2;
    } else {
        return 4;
    }
}

std::string SdServer::gen_detail(const SDGenerationParams& gp) {
    return std::to_string(gp.batch_count.value_or(1)) +
           "x[" + std::to_string(gp.width.value_or(0)) + "x" + std::to_string(gp.height.value_or(0)) +
           ";" + std::to_string(gp.sample_params.sample_steps.value_or(0)) + "]";
}

int SdServer::tile_tune(int src, double overlap) {
    constexpr int max_tile_size = 80;
    constexpr int vae_coef      = 8;
    constexpr int vae_roundup   = 4;
    double vae                  = src / double(vae_coef);
    if (vae < max_tile_size) {
        return static_cast<int>(std::ceil(vae));
    }
    double ovr   = std::ceil(overlap * max_tile_size);
    double tiles = (int)std::ceil((vae + ovr) / (max_tile_size - ovr));
    int res      = static_cast<int>(std::ceil(vae / (tiles - (tiles - 1) * overlap)));
    int rem      = res % vae_roundup;
    return rem == 0 ? res : res + vae_roundup - rem;
}

void SdServer::do_cancel(const std::string& job_id, httplib::Response& res) {
    AsyncJobManager& manager = *rt.async_job_manager;
    std::lock_guard<std::mutex> lock(manager.mutex);
    purge_expired_jobs(manager);

    auto it = manager.jobs.find(job_id);
    if (it == manager.jobs.end()) {
        if (manager.expired_jobs.find(job_id) != manager.expired_jobs.end()) {
            res.status = 410;
            res.set_content(R"({"error":"job expired"})", "application/json");
        } else {
            res.status = 404;
            res.set_content(R"({"error":"job not found"})", "application/json");
        }
        return;
    }

    auto& job = *it->second;
    if (job.status == AsyncJobStatus::Queued) {
        if (!cancel_queued_job(manager, job)) {
            res.status = 409;
            res.set_content(R"({"error":"job queue state changed before cancellation"})", "application/json");
            return;
        }
        res.status = 200;
        res.set_content(make_async_job_json(manager, job).dump(), "application/json");
        return;
    }

    if (job.status == AsyncJobStatus::Generating) {
        res.status = 409;
        res.set_content(R"({"error":"job is currently generating and cannot be interrupted yet"})", "application/json");
        return;
    }

    res.status = 200;
    res.set_content(make_async_job_json(manager, job).dump(), "application/json");
}

void SdServer::do_job_info(const std::string& job_id, httplib::Response& res) {
    AsyncJobManager& manager = *rt.async_job_manager;
    std::lock_guard<std::mutex> lock(manager.mutex);
    purge_expired_jobs(manager);
    auto it = manager.jobs.find(job_id);
    if (it == manager.jobs.end()) {
        if (manager.expired_jobs.find(job_id) != manager.expired_jobs.end()) {
            res.status = 410;
            res.set_content(R"({"error":"job expired"})", "application/json");
        } else {
            res.status = 404;
            res.set_content(R"({"error":"job not found"})", "application/json");
        }
        return;
    }

    res.status = 200;
    res.set_content(make_async_job_json(manager, *it->second).dump(), "application/json");
}

[[maybe_unused]] static void akv_signal_handler(int n) {
    LOG_ERROR("### signal_handler(%d)", n);
    if (auto p = SdServer::instance()) {
        p->stop();
    }
}

void SdServer::run() {
    Akvis::CrashReporter cr;

    LOG_VERBOSE("version: %s", version_string().c_str());
    LOG_VERBOSE("%s", sd_get_system_info());
    LOG_VERBOSE("%s", svr_params.to_string().c_str());
    LOG_VERBOSE("%s", ctx_params.to_string().c_str());
    LOG_VERBOSE("%s", default_gen_params.to_string().c_str());

    std::vector<LoraEntry> lora_cache;
    std::mutex lora_mutex;
    refresh_lora_cache(rt);

    SDOptPtr sd_ctx_params        = ctx_params.to_context_opt();
    if (!ctx_params.model_path.empty() || !ctx_params.diffusion_model_path.empty()) {
        rt.sd_ctx.reset(create_sd_context(sd_ctx_params));
    }

    svr.set_exception_handler([](const auto& req, auto& res, std::exception_ptr ep) {
        char buf[1024];
        try {
            std::rethrow_exception(ep);
        } catch (std::exception& e) {
            snprintf(buf, sizeof(buf), "Exception caught: %s", e.what());
        } catch (...) {  // See the following NOTE
            strncpy(buf, "Unknown exception caught", std::size(buf));
        }
        res.status = 500;
        json err;
        err["error"]   = "server_error";
        err["message"] = buf;
        res.set_content(err.dump(), "application/json");
        LOG_ERROR("ERR: %s", buf);
    });

    svr.set_pre_routing_handler([](const httplib::Request& req, httplib::Response& res) {
        std::string origin = req.get_header_value("Origin");
        if (origin.empty()) {
            origin = "*";
        }
        res.set_header("Access-Control-Allow-Origin", origin);
        res.set_header("Access-Control-Allow-Credentials", "true");
        res.set_header("Access-Control-Allow-Methods", "*");
        res.set_header("Access-Control-Allow-Headers", "*");

        if (req.method == "OPTIONS") {
            res.status = 204;
            return httplib::Server::HandlerResponse::Handled;
        }
#if 0
            auto st = as_string(std::chrono::system_clock::now());
            std::string msg = st + " " + req.remote_addr + " " + req.path;
            if (!req.body.empty()) {
                if (req.body.size() > 1024) {
                    msg.append(" ***too big***");
                } else {
                    msg.append(" body:\n");
                    msg.append(req.body);
                }
            }
            LOG_DEBUG("%s", msg.c_str());
#endif
        return httplib::Server::HandlerResponse::Unhandled;
    });

    // index html
    std::string index_html;
#ifdef HAVE_INDEX_HTML
    index_html.assign(reinterpret_cast<const char*>(index_html_bytes), index_html_size);
#else
    index_html = "Stable Diffusion Server is running (AKVIS extensions enabled)";
#endif
    register_index_endpoints(svr, svr_params, index_html);
    register_sdcpp_api_endpoints(svr, rt);
    register_akvis_api_endpoints(svr, rt);

    svr.set_socket_options([](socket_t s) {
        httplib::detail::set_socket_opt(s, SOL_SOCKET, SO_REUSEADDR, 0);
        // httplib::detail::set_socket_opt(s, SOL_SOCKET, SO_REUSEPORT, 0);
    });

    std::thread t_clock([this]() {
        while (!exit_flag.load()) {
            constexpr int sleep_ms        = 1000;
            constexpr int tick_per_minute = 60 * 1000 / sleep_ms;
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
            // если задано число минут простоя для освобождения ресурсов, и прошло указанное число тиков, дропаем контекст
            auto ticks = tick_count++;
            // проверять время имеет смысл только если контекст вообще есть и таймаут задан
            if (rt.sd_ctx && svr_params.free_after > 0) {
                // if (ticks % tick_per_minute == 0) {
                //     LOG_DEBUG("%d of %d minutes passed", ticks / tick_per_minute, svr_params.free_after);
                // }
                if (svr_params.free_after > 0 && ticks / tick_per_minute >= svr_params.free_after) {
                    // пока расчет держит мутекс, даже не дергаемся, пусть часы тикают
                    if (auto m = rt.async_job_manager; m && m->mutex.try_lock()) {
                        // а вот если взяли мутекс, и при этом текущий tick_count больше таймаута -- рубим контекст
                        if (tick_count.load() / tick_per_minute >= svr_params.free_after) {
                            LOG_INFO("idle timeout: free resources");
                            drop_context();
                            tick_count = 0;
                        }
                        // мутекс надо вернуть
                        m->mutex.unlock();
                    }
                }
            }
        }
    });

#ifndef _WIN32
    std::signal(SIGINT,  akv_signal_handler);
    std::signal(SIGTERM, akv_signal_handler);
#endif // _WIN32
    do {
        reloading  = false;
        tick_count = 0;

        LOG_INFO("listening on: %s:%d\n", svr_params.listen_ip.c_str(), svr_params.listen_port);
        if (!svr.bind_to_port(svr_params.listen_ip, svr_params.listen_port)) {
            LOG_ERROR("bind_to_port(%s:%d) failed", svr_params.listen_ip.c_str(), svr_params.listen_port);
            throw std::runtime_error("Error binding port: " + std::to_string(svr_params.listen_port));
        }
        if (!svr_params.delay_init) {
            LOG_INFO("Initializing...");
            initialize_ctx();
        }
        LOG_INFO("Listening...");
        svr.listen_after_bind();
        LOG_INFO("done listening%s", (reloading ? ", reloading..." : "."));
    } while (reloading);
    // LOG_DEBUG("server exiting");

    // cleanup tick thread
    exit_flag = true;
    if (t_clock.joinable()) {
        // LOG_DEBUG("waiting ticker");
        t_clock.join();
    }
}

static void apply_constrain( json& j, const std::string& key, const json& constrain ) {
    if (auto k = key.find('.'); k != key.npos) {
        apply_constrain( j[key.substr(0,k)], key.substr(k+1), constrain );
    } else {
        try {
            if (constrain.is_primitive()) {
                j[key] = constrain; // литерал -- жестко прибит гвоздями
            } else if (constrain.is_object() && constrain.contains("min") && constrain.contains("max")) {
                if (!j.contains(key)) { // если параметр не задан, ставим дефолт
                    if (constrain.contains("default")) {
                        j[key] = constrain["default"];
                    }
                } else if (key == "width" || key == "height") { // ширина и высота связаны, обрабатываем особым образом
                    auto h = j["height"].get<int>();
                    auto w = j["width"].get<int>();
                    auto cmin = constrain["min"].get<int>();
                    auto cmax = constrain["max"].get<int>();
                    if (auto hw = std::max(h,w); hw > cmax) {
                        j["width"]  = cmax * w / hw;
                        j["height"] = cmax * h / hw;
                    } else if (hw < cmin) {
                        j["width"]  = cmin * w / hw;
                        j["height"] = cmin * h / hw;
                    }
                } else { // параметр задан, и это не ширина/высота. правим
                    auto v = j[key];
                    if (v < constrain["min"]) {
                        j[key] = constrain["min"];
                    } else if (v > constrain["max"]) {
                        j[key] = constrain["max"];
                    }
                }
            } else if (constrain.is_array() && constrain.size() > 0) {
                if (!j.contains(key)) {
                    j[key] = constrain.front();
                } else {
                    auto v = j[key];
                    bool found = false;
                    int n = (int)constrain.size();
                    for (int i = 0; i < n; ++i) {
                        if (constrain[i] == v) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        j[key] = constrain.front();
                    }
                }
            }
        } catch(std::exception& ex) {
            LOG_ERROR("apply_constrain(%s,%s): exception caught %s", key.c_str(), constrain.dump().c_str(), ex.what());
        } catch(...) {
            LOG_ERROR("apply_constrain(%s,%s): unknown exception caught", key.c_str(), constrain.dump().c_str());
        }
    }
}

json SdServer::apply_constrains(const json& body, const std::string& model_name) const {
    json res = body;
    auto jm  = model_json(model_name);
    if (!jm.empty() && jm.contains("constrains") && jm["constrains"].is_object())
    {
        for (const auto& [k,v]: jm["constrains"].items()) {
            apply_constrain(res, k, v);
        }
    }
    return res;
}

json SdServer::model_json(std::string model_name) const {
    json res;

    if (model_name.empty() && !default_model.empty()) {
        model_name = default_model;
    }
    int model_index = -1;
    if (model_name.empty()) {
        model_index = 0; // дефолтная модель -- первая валидная
    } else {
        const json& m = json_cfg["models"];
        for (int i = 0, n = int(m.size()); i < n; ++i) {
            if (m[i].is_object() && m[i].contains("name") && m[i]["name"].is_string() && m[i].value("name","") == model_name) {
                model_index = i;
                break;
            }
        }
    }
    if (model_index >= 0) {
        res = json_cfg["models"][model_index];
    }
    return res;
}

bool SdServer::switch_to_model(const std::string& model_name) {
    LOG_VERBOSE("switch_to_model(\"%s\")", model_name.c_str());

    const bool cfg_is_new = json_cfg.contains("models") && json_cfg["models"].is_array();
    if (!cfg_is_new) {
        // в старом конфиге может быть только Z-Image-Turbo и никакого переключения нет
        return model_name.empty() || model_name == "Z-Image-Turbo";
    }

    const json jm = model_json(model_name);
    if (jm.empty()) {
        return false; // не нашлось такой модели в конфиге
    }
    std::string new_name = jm["name"].get<std::string>();
    if (current_model == new_name) {
        return true; // переключаться не надо, текущая модель как раз та что требуется
    }

    // пока делаем грубо и примитивно
    drop_context();

    // скидываем на дефолт
    ctx_params = SDContextParams{};
    default_gen_params = SDGenerationParams{};
    set_akvis_defaults();
    parse_json_config(json_cfg);

    // парсим для текущей модели
    parse_json_config(jm);
    fix_relative_paths();
    current_model = new_name;
    ensure_ctx();
    LOG_VERBOSE("current_model = %s", current_model.c_str());
    return true;
}

SdServer* SdServer::instance_ = nullptr;

SdServer* SdServer::instance() noexcept {
    return instance_;
}

// K13 END

