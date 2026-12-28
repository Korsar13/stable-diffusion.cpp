#ifndef AKVIS_RUNTIME_H
#define AKVIS_RUNTIME_H

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <span>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <future>
#include <optional>
#include "json.hpp"
#include "stable-diffusion.h"

#include "dgl_scripts.h"

namespace httplib { struct Request; struct Response; }

using json = nlohmann::json;

template <typename T, auto fn>
using c_unique_ptr = std::unique_ptr<T, decltype([](const auto ptr){ return fn(ptr); })>;

using dgl_ctx_ptr = c_unique_ptr<sd_dgl_ctx_t, sd_dgl_ctx_free>;

namespace nlohmann {
    template <typename T>
    struct adl_serializer<std::optional<T>> {
        static void to_json(json& out, const std::optional<T>& value) {
            out = value ? json(*value) : json(nullptr);
        }
        static void from_json(const json& in, std::optional<T>& value) {
            value = in.is_null() ? std::nullopt : std::optional<T>(in.get<T>());
        }
    };
}

template <typename T>
std::ostream& operator<<(std::ostream& out, const std::optional<T>& value) {
    if (!value)
        return out << "unset";
    if constexpr (std::is_same_v<T, bool>)
        return out << (*value ? "true" : "false");
    else
        return out << *value;
}

struct AkvisServerParams {
    std::string models_root_path;
    std::string listen_ip       = "127.0.0.1";
    int listen_port             = 1234;
    std::string default_model;
    bool delay_init             = false;
    std::atomic<int> free_after{0};  // idle minutes before the context is dropped; 0 disables
    std::string lora_model_dir;       // relative paths are resolved against models_root_path
    std::string max_vram;             // passed to sd_dgl_ctx_set("max_vram", ...) verbatim
    bool mmap                    = true;
    bool offload_to_cpu          = true;
    int completed_ttl_seconds    = 600;
    int failed_ttl_seconds       = 600;
    sd_log_level_t log_level         = SD_LOG_WARN;
    std::string serve_html_path;
    bool normal_exit             = false;
};

// One "models" entry of config.json. Routing: ip-adapter -> SDXL+IP-Adapter,
// model -> SDXL, otherwise DiT.
struct AkvisWorkload {
    std::string name;
    std::string tag;
    std::string family;
    std::string model;          // "model": SDXL/SD1.5 checkpoint
    std::string vae;            // "vae"; empty means take the VAE from the checkpoint
    std::string diffusion_model;  // "diffusion-model"
    std::string llm;              // "llm"
    std::string clip_vision;      // "clip_vision"
    std::string ip_adapter;       // "ip-adapter"
    std::string control_net;      // "control-net"
    json constrains = json::object();
    std::vector<std::string> loras;  // informational: LoRA file names offered for this workload

    // SDXL routes fall back to the checkpoint VAE; DiT routes require an explicit one.
    std::string resolved_vae() const {
        return vae.empty() ? model : vae;
    }

    std::vector<std::string> missing_files() const;
};

enum class AkvisRoute {
    Dit,
    Sdxl,
    SdxlIpAdapter,
};

const char* akvis_route_name(AkvisRoute route);
AkvisRoute akvis_route_for(const AkvisWorkload& workload);

struct AkvisImageGenRequest {
    std::string id;       // Akvis-Request-ID header; also the job id
    std::string req_body;  // raw JSON body; parsed by the worker thread
};

// Retained IP-Adapter token projection. Tensors are independent of sd_dgl_ctx_t, so the
// cache survives drop_context().
struct IpaTokenPair {
    sd_tensor_t* positive = nullptr;
    sd_tensor_t* negative = nullptr;

    ~IpaTokenPair() {
        if (positive) sd_tensor_free(positive);
        if (negative) sd_tensor_free(negative);
    }

    IpaTokenPair() = default;
    IpaTokenPair(const IpaTokenPair&) = delete;
    IpaTokenPair& operator=(const IpaTokenPair&) = delete;

    IpaTokenPair(IpaTokenPair&& other) noexcept
        : positive(other.positive), negative(other.negative) {
        other.positive = nullptr;
        other.negative = nullptr;
    }

    IpaTokenPair& operator=(IpaTokenPair&& other) noexcept {
        if (this != &other) {
            if (positive) sd_tensor_free(positive);
            if (negative) sd_tensor_free(negative);
            positive          = other.positive;
            negative          = other.negative;
            other.positive    = nullptr;
            other.negative    = nullptr;
        }
        return *this;
    }
};

class AkvisJobManager;
class AkvisServer;
struct AkvisJob;
struct AkvisGenerationParams;

struct AkvisServerRuntime {
    dgl_ctx_ptr ctx;             // caches loaded model components across runs
    std::mutex ctx_mtx;          // serializes context use: generation vs drop/reload
    AkvisServerParams server_params;
    json json_cfg;               // full config.json content
    std::vector<AkvisWorkload> workloads;
    std::string current_model;   // workload name; empty until resolved from the config
    std::string config_path;     // file the config was loaded from; used by reload
    std::atomic<int64_t> last_activity_ms{0};
    std::unique_ptr<AkvisJobManager> job_mgr;
    AkvisServer* server = nullptr;  // owner; set by the AkvisServer constructor

    // Guards json_cfg/workloads/current_model against /reload replacing them while
    // a worker job reads them. Always a leaf lock: never hold it while taking ctx_mtx.
    mutable std::mutex cfg_mtx;

    // IP-Adapter token cache. Key: hash(adapter path + clip vision path + reference bytes).
    std::mutex ipa_cache_mtx;
    std::unordered_map<uint64_t, IpaTokenPair> ipa_cache;

    ~AkvisServerRuntime();

    void drop_context();
    bool drop_context_if_idle(int64_t idle_ms);
    bool ensure_context(std::string& error);
    bool switch_workload(const std::string& name, std::string& error);
    bool reload_config(std::string& error);

    // find_workload does not lock; callers must hold cfg_mtx or otherwise guarantee the
    // workloads vector is stable. get_workload locks and returns a stable copy.
    const AkvisWorkload* find_workload(const std::string& name) const;
    AkvisWorkload get_workload(const std::string& name) const;
    json apply_constrains(const json& body, const std::string& model_name) const;

    // Runs the generated DGL script for one prepared request. Holds ctx_mtx for the whole
    // call (token projection run + main run) and re-creates the context if it was dropped.
    std::vector<std::string> generate_and_encode(const AkvisWorkload& workload,
                                                 AkvisRoute route,
                                                 AkvisGenerationParams& params,
                                                 const AkvisDglParams& dgl_params,
                                                 const std::string& output_format,
                                                 int output_compression,
                                                 AkvisJob* job,
                                                 json& output_info,
                                                 std::string& error_message);

private:
    bool ensure_context_locked(std::string& error);
    void apply_ctx_settings(sd_dgl_ctx_t* ctx) const;
};

// C++17 returns std::string from path::u8string(); C++20 returns std::u8string.
inline std::string path_to_u8(const std::filesystem::path& p) {
    auto s = p.u8string();
    if constexpr (std::is_same_v<std::decay_t<decltype(s)>, std::u8string>) {
        return std::string(reinterpret_cast<const char*>(s.data()), s.size());
    } else {
        return s;
    }
}

std::string base64_encode(const std::span<uint8_t> bytes);
std::string base64_encode(const void* data, size_t size);
int64_t unix_timestamp_now_ms();
std::string req_id(const httplib::Request& req);
std::string as_string(const std::chrono::system_clock::time_point& t);
constexpr int default_value_length_limit = 30;
std::string short_dump(const json& a, int limit_length = default_value_length_limit);
std::string json_delta_as_string(const json& a, const json& b, int limit_length = default_value_length_limit);

std::string normalize_output_format(std::string output_format);
std::vector<std::string> supported_img_output_formats(bool allow_webp);

#endif  // AKVIS_RUNTIME_H