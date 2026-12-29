#include "my_server.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string_view>
#include <thread>

#include "async_jobs.h"
#include "routes.h"
#include "vendor/gen_params.h"
#include "vendor/log.h"
#include "vendor/media_io.h"
#include "vendor/resource_owners.hpp"

#ifdef HAVE_INDEX_HTML
#include "frontend/dist/gen_index_html.h"
#endif

#ifdef _WIN32
#include "win32utils.h"
static constexpr wchar_t registry_key[] = L"Software\\AKVIS\\GenAI";
#endif

namespace fs = std::filesystem;

namespace {

std::string shorten_string(const std::string& s, int limit_length) {
    std::string res = s;
    if (limit_length > 8 && s.size() > limit_length) {
        if (s.front() == '\"') {
            res.resize(limit_length);
            res[limit_length - 4] = '.';
            res[limit_length - 3] = '.';
            res[limit_length - 2] = '.';
            res[limit_length - 1] = '\"';
        } else {
            res.resize(limit_length);
            res[limit_length - 3] = '.';
            res[limit_length - 2] = '.';
            res[limit_length - 1] = '.';
        }
    }
    return res;
}

// A literal constrain pins the value; min/max clamp (width/height scale together);
// an array restricts to its members, the first member being the default. Nested keys use '.'.
void apply_constrain(json& j, const std::string& key, const json& constrain) {
    if (auto k = key.find('.'); k != key.npos) {
        apply_constrain(j[key.substr(0, k)], key.substr(k + 1), constrain);
    } else {
        try {
            if (constrain.is_primitive()) {
                j[key] = constrain;
            } else if (constrain.is_object() && constrain.contains("min") && constrain.contains("max")) {
                if (!j.contains(key)) {
                    if (constrain.contains("default")) {
                        j[key] = constrain["default"];
                    }
                } else if (key == "width" || key == "height") {
                    auto h    = j["height"].get<int>();
                    auto w    = j["width"].get<int>();
                    auto cmin = constrain["min"].get<int>();
                    auto cmax = constrain["max"].get<int>();
                    if (auto hw = std::max(h, w); hw > cmax) {
                        j["width"]  = cmax * w / hw;
                        j["height"] = cmax * h / hw;
                    } else if (hw < cmin) {
                        j["width"]  = cmin * w / hw;
                        j["height"] = cmin * h / hw;
                    }
                } else {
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
                    auto v   = j[key];
                    bool found = false;
                    int n    = (int)constrain.size();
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
        } catch (std::exception& ex) {
            LOG_ERROR("apply_constrain(%s,%s): exception caught %s", key.c_str(), constrain.dump().c_str(), ex.what());
        } catch (...) {
            LOG_ERROR("apply_constrain(%s,%s): unknown exception caught", key.c_str(), constrain.dump().c_str());
        }
    }
}

// FNV-1a over the adapter/vision weight paths and the reference image bytes.
uint64_t ipa_cache_key(const std::string& adapter, const std::string& vision, const sd_tensor_t* ref) {
    uint64_t h = 1469598103934665603ull;
    auto mix  = [&h](uint8_t b) {
        h ^= b;
        h *= 1099511628211ull;
    };
    auto mix_str = [&mix](const std::string& s) {
        for (char c : s) {
            mix(static_cast<uint8_t>(c));
        }
        mix(0);
    };
    mix_str(adapter);
    mix_str(vision);
    if (ref) {
        size_t rank = sd_tensor_rank(ref);
        for (size_t i = 0; i < rank; ++i) {
            int64_t d = sd_tensor_dim(ref, i);
            for (int shift = 56; shift >= 0; shift -= 8) {
                mix(static_cast<uint8_t>(static_cast<uint64_t>(d) >> shift));
            }
        }
        const auto* bytes = static_cast<const uint8_t*>(sd_tensor_data(ref));
        size_t n          = sd_tensor_byte_size(ref);
        for (size_t i = 0; i < n; ++i) {
            mix(bytes[i]);
        }
    }
    return h;
}

void dgl_generation_progress_cb(const sd_generation_progress_t* progress, void* data) {
    auto* job = static_cast<AkvisJob*>(data);
    // sample_pass lives in the "sampling" stage payload only; -1 keeps the previous value.
    const auto* sampling = progress->stage && std::string_view(progress->stage) == "sampling"
                               ? static_cast<const sd_sampling_progress_t*>(progress->stage_data)
                               : nullptr;
    const int sample_pass = sampling ? sampling->sample_pass : -1;
    LOG_DEBUG("job %s progress: stage=%s detail=%s pass=%d completed=%lld/%lld unit=%s",
              job->id.c_str(),
              progress->stage,
              progress->detail,
              sample_pass,
              (long long)progress->completed,
              (long long)progress->total,
              progress->unit);
    akvis_update_progress(*job,
                          progress->stage,
                          progress->detail,
                          sample_pass,
                          progress->completed,
                          progress->total,
                          progress->unit);
}

// Registers the DGL progress callback for the duration of a generate_and_encode() call.
// The caller holds ctx_mtx, so the context is idle at registration and at clearing.
class DglProgressGuard {
    sd_dgl_ctx_t* ctx_;
    AkvisJob* job_;

public:
    DglProgressGuard(sd_dgl_ctx_t* ctx, AkvisJob* job) : ctx_(ctx), job_(job) {
        if (job_) {
            sd_dgl_ctx_set_progress_callback(ctx_, &dgl_generation_progress_cb, job_, nullptr);
        }
    }
    ~DglProgressGuard() {
        if (job_) {
            sd_dgl_ctx_set_progress_callback(ctx_, nullptr, nullptr, nullptr);
        }
    }
    DglProgressGuard(const DglProgressGuard&)            = delete;
    DglProgressGuard& operator=(const DglProgressGuard&) = delete;
};

// Polls job.cancel_requested while the worker executes a run and requests cooperative
// cancellation. The caller holds ctx_mtx until the monitor has joined, so the context
// stays alive and cancellation cannot reach another request.
class JobCancellationMonitor {
    std::mutex mutex_;
    std::condition_variable cv_;
    bool done_ = false;
    std::thread thread_;

public:
    template <typename Cancel>
    JobCancellationMonitor(const AkvisJob& job, Cancel cancel)
        : thread_([this, &job, cancel = std::move(cancel)]() {
              std::unique_lock<std::mutex> lock(mutex_);
              while (!done_) {
                  if (job.cancel_requested.load()) {
                      cancel();
                      return;
                  }
                  cv_.wait_for(lock, std::chrono::milliseconds(10));
              }
          }) {}

    ~JobCancellationMonitor() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    JobCancellationMonitor(const JobCancellationMonitor&)            = delete;
    JobCancellationMonitor& operator=(const JobCancellationMonitor&) = delete;
};

void print_cli_usage(const char* argv0) {
    std::cout << "Usage: " << (argv0 ? argv0 : "akvis-server") << " [options]\n"
              << "\nServer options (command line overrides config.json):\n"
              << "  -l, --listen-ip <ip>                listen address (default: 127.0.0.1)\n"
              << "      --listen-port <port>            listen port (default: 1234)\n"
              << "      --default-model <name>          workload selected at startup\n"
              << "      --delay-init | --no-delay-init  defer initialization until first generation\n"
              << "      --free-after <minutes>          drop the DGL context after N idle minutes (0 disables)\n"
              << "      --lora-model-dir <path>         LoRA directory; relative paths resolve against models-root-path\n"
              << "      --max-vram <value>              passed to the DGL context verbatim (default: -0.5)\n"
              << "      --mmap | --no-mmap              memory-map model files (default: true)\n"
              << "      --offload-to-cpu | --no-offload-to-cpu\n"
              << "                                      offload unused weights to CPU (default: true)\n"
              << "      --models-root-path <path>       root for relative model paths\n"
              << "      --serve-html-path <path>        HTML file served at the root URL\n"
              << "      --max-pending-jobs <n>          maximum number of queued jobs (default: 64)\n"
              << "      --completed-ttl-seconds <n>     retention time for completed jobs (default: 600)\n"
              << "      --failed-ttl-seconds <n>        retention time for failed/cancelled jobs (default: 600)\n"
              << "      --log-level <level>             one of [debug, verbose, info, warn, error] (default: warn)\n"
              << "  -v, --verbose                       equivalent to --log-level verbose\n"
              << "  -h, --help                          show this help and exit\n"
              << std::endl;
}

bool parse_cli_int(const std::string& s, long long& out) {
    if (s.empty()) {
        return false;
    }
    char* end = nullptr;
    errno     = 0;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') {
        return false;
    }
    out = v;
    return true;
}

// Command line arguments override config.json values; applied after parse_config().
bool parse_cli_args(int argc, const char** argv, AkvisServerRuntime& runtime) {
    auto& sp   = runtime.server_params;
    auto& jobs = *runtime.job_mgr;

    int i = 1;
    while (i < argc) {
        std::string arg = argv[i++];
        std::string val;
        auto need_val = [&](const char* name) -> bool {
            if (i >= argc) {
                LOG_ERROR("error: missing value for argument \"%s\"", name);
                return false;
            }
            val = argv[i++];
            return true;
        };
        auto bad_int = [&](const char* name) {
            LOG_ERROR("error: invalid value for argument \"%s\": \"%s\"", name, val.c_str());
        };

        if (arg == "-h" || arg == "--help") {
            print_cli_usage(argc > 0 && argv ? argv[0] : "akvis-server");
            exit(0);
        } else if (arg == "-l" || arg == "--listen-ip") {
            if (!need_val("--listen-ip")) return false;
            sp.listen_ip = val;
        } else if (arg == "--listen-port") {
            long long v = 0;
            if (!need_val("--listen-port")) return false;
            if (!parse_cli_int(val, v) || v < 0 || v > 65535) {
                bad_int("--listen-port");
                return false;
            }
            sp.listen_port = (int)v;
        } else if (arg == "--default-model") {
            if (!need_val("--default-model")) return false;
            sp.default_model = val;
        } else if (arg == "--delay-init") {
            sp.delay_init = true;
        } else if (arg == "--no-delay-init") {
            sp.delay_init = false;
        } else if (arg == "--free-after") {
            long long v = 0;
            if (!need_val("--free-after")) return false;
            if (!parse_cli_int(val, v) || v < 0) {
                bad_int("--free-after");
                return false;
            }
            sp.free_after = (int)v;
        } else if (arg == "--lora-model-dir") {
            if (!need_val("--lora-model-dir")) return false;
            sp.lora_model_dir = val;
        } else if (arg == "--max-vram") {
            if (!need_val("--max-vram")) return false;
            sp.max_vram = val;
        } else if (arg == "--mmap") {
            sp.mmap = true;
        } else if (arg == "--no-mmap") {
            sp.mmap = false;
        } else if (arg == "--offload-to-cpu") {
            sp.offload_to_cpu = true;
        } else if (arg == "--no-offload-to-cpu") {
            sp.offload_to_cpu = false;
        } else if (arg == "--models-root-path") {
            if (!need_val("--models-root-path")) return false;
            sp.models_root_path = val;
        } else if (arg == "--serve-html-path") {
            if (!need_val("--serve-html-path")) return false;
            sp.serve_html_path = val;
        } else if (arg == "--max-pending-jobs") {
            long long v = 0;
            if (!need_val("--max-pending-jobs")) return false;
            if (!parse_cli_int(val, v) || v <= 0) {
                bad_int("--max-pending-jobs");
                return false;
            }
            jobs.max_pending_jobs = (size_t)v;
        } else if (arg == "--completed-ttl-seconds") {
            long long v = 0;
            if (!need_val("--completed-ttl-seconds")) return false;
            if (!parse_cli_int(val, v) || v < 0) {
                bad_int("--completed-ttl-seconds");
                return false;
            }
            jobs.completed_ttl_seconds = v;
        } else if (arg == "--failed-ttl-seconds") {
            long long v = 0;
            if (!need_val("--failed-ttl-seconds")) return false;
            if (!parse_cli_int(val, v) || v < 0) {
                bad_int("--failed-ttl-seconds");
                return false;
            }
            jobs.failed_ttl_seconds = v;
        } else if (arg == "--log-level") {
            if (!need_val("--log-level")) return false;
            sd_log_level_t lvl = sp.log_level;
            if (!parse_log_level(val, lvl)) {
                LOG_ERROR("error: invalid log level \"%s\", must be one of [debug, verbose, info, warn, error]", val.c_str());
                return false;
            }
            sp.log_level = lvl;
            log_level    = lvl;  // apply immediately so the rest of startup honors it
        } else if (arg == "-v" || arg == "--verbose") {
            sp.log_level = SD_LOG_VERBOSE;
            log_level    = SD_LOG_VERBOSE;
        } else {
            LOG_ERROR("error: unknown argument: %s", arg.c_str());
            return false;
        }
    }
    return true;
}

}  // namespace

// ---- free helpers (runtime.h) ----

std::string base64_encode(const std::span<uint8_t> bytes) {
    return base64_encode(bytes.data(), bytes.size());
}

std::string base64_encode(const void* data, size_t size) {
    static constexpr char k_base64_chars[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789+/";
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
        ret.append(4 - t, '=');
    }
    return ret;
}

int64_t unix_timestamp_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string req_id(const httplib::Request& req) {
    if (req.has_header("Akvis-Request-ID")) {
        return req.get_header_value("Akvis-Request-ID");
    }
    return {};
}

std::string as_string(const std::chrono::system_clock::time_point& t) {
    std::time_t tt = std::chrono::system_clock::to_time_t(t);
    char buf[32];
    strftime(buf, sizeof(buf), "%F %X", std::localtime(&tt));
    return buf;
}

std::string short_dump(const json& x, int limit_length) {
    if (x.is_primitive()) {
        return shorten_string(to_string(x), limit_length);
    }
    if (x.is_array()) {
        std::string res{"[ "};
        for (const auto& i : x) {
            res += short_dump(i, limit_length);
            res += ", ";
        }
        if (res.size() > 2) {
            res.pop_back();
        }
        res.back() = ']';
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
            res.pop_back();
        }
        res.back() = '}';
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
                } else if (it.value() != b[it.key()]) {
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
                res.resize(res.size() - 1);
            }
            res.back() = '}';
        }
    }
    return res;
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

// ---- routing ----

const char* akvis_route_name(AkvisRoute route) {
    switch (route) {
        case AkvisRoute::Dit:
            return "dit";
        case AkvisRoute::Sdxl:
            return "sdxl";
        case AkvisRoute::SdxlIpAdapter:
            return "sdxl-ip-adapter";
    }
    return "unknown";
}

AkvisRoute akvis_route_for(const AkvisWorkload& workload) {
    if (!workload.ip_adapter.empty()) {
        return AkvisRoute::SdxlIpAdapter;
    }
    if (!workload.model.empty()) {
        return AkvisRoute::Sdxl;
    }
    return AkvisRoute::Dit;
}

std::vector<std::string> AkvisWorkload::missing_files() const {
    std::vector<std::string> res;
    auto check = [&res](const std::string& fn) {
        if (!fn.empty() && !fs::exists(fs::u8path(fn))) {
            res.push_back(fn);
        }
    };
    check(model);
    check(vae);
    check(diffusion_model);
    check(llm);
    check(clip_vision);
    check(ip_adapter);
    check(control_net);
    return res;
}

// ---- library log bridge ----

static void akvis_sd_log_cb(enum sd_log_level_t level, const char* text, void* data) {
    (void)data;
    log_fn(level, text, log_level, log_color);
}

// ---- AkvisServerRuntime ----

AkvisServerRuntime::~AkvisServerRuntime() {
    // IP-Adapter cache tensors are retained and independent of the context; their own
    // destructors release them. Drop the context first so nothing outlives it.
    ctx.reset();
}

void AkvisServerRuntime::drop_context() {
    std::lock_guard<std::mutex> lock(ctx_mtx);
    if (ctx) {
        ctx.reset();
        LOG_INFO("context dropped");
    }
}

bool AkvisServerRuntime::drop_context_if_idle(int64_t idle_ms) {
    // Never block the tick thread on a running generation; retry on the next tick.
    std::unique_lock<std::mutex> lock(ctx_mtx, std::try_to_lock);
    if (!lock.owns_lock() || !ctx) {
        return false;
    }
    if (unix_timestamp_now_ms() - last_activity_ms.load() < idle_ms) {
        return false;
    }
    ctx.reset();
    LOG_INFO("idle timeout: free resources");
    return true;
}

bool AkvisServerRuntime::ensure_context(std::string& error) {
    std::lock_guard<std::mutex> lock(ctx_mtx);
    return ensure_context_locked(error);
}

bool AkvisServerRuntime::ensure_context_locked(std::string& error) {
    if (ctx) {
        return true;
    }

    AkvisWorkload workload;
    {
        std::lock_guard<std::mutex> lock(cfg_mtx);
        const AkvisWorkload* w = find_workload(current_model);
        if (!w) {
            error = current_model.empty() ? "no model configured" : "unknown model: " + current_model;
            return false;
        }
        workload = *w;
    }

    if (auto missing = workload.missing_files(); !missing.empty()) {
        std::string msg = "Not loaded files:";
        for (const auto& s : missing) {
            msg += "\n";
            msg += s;
        }
        LOG_ERROR("%s", msg.c_str());
        error = msg;
        return false;
    }

    sd_dgl_ctx_t* raw = sd_dgl_ctx_create();
    if (!raw) {
        error = "sd_dgl_ctx_create failed";
        return false;
    }
    apply_ctx_settings(raw);
    ctx.reset(raw);
    last_activity_ms.store(unix_timestamp_now_ms());
    LOG_INFO("dgl context ready for workload \"%s\" (%s)",
             workload.name.c_str(),
             akvis_route_name(akvis_route_for(workload)));
    return true;
}

void AkvisServerRuntime::apply_ctx_settings(sd_dgl_ctx_t* ctx) const {
    const auto& sp = server_params;
    if (!sp.max_vram.empty()) {
        sd_dgl_ctx_set(ctx, "max_vram", sp.max_vram.c_str());
    }
    sd_dgl_ctx_set(ctx, "auto_fit", "false");
    sd_dgl_ctx_set(ctx, "enable_mmap", sp.mmap ? "true" : "false");
}

const AkvisWorkload* AkvisServerRuntime::find_workload(const std::string& name) const {
    for (const auto& w : workloads) {
        if (w.name == name) {
            return &w;
        }
    }
    return nullptr;
}

AkvisWorkload AkvisServerRuntime::get_workload(const std::string& name) const {
    std::lock_guard<std::mutex> lock(cfg_mtx);
    const AkvisWorkload* w = find_workload(name);
    return w ? *w : AkvisWorkload{};
}

json AkvisServerRuntime::apply_constrains(const json& body, const std::string& model_name) const {
    json res = body;
    std::lock_guard<std::mutex> lock(cfg_mtx);
    std::string name = model_name.empty() ? server_params.default_model : model_name;
    const AkvisWorkload* w = find_workload(name);
    if (w && w->constrains.is_object()) {
        for (const auto& [k, v] : w->constrains.items()) {
            apply_constrain(res, k, v);
        }
    }
    return res;
}

bool AkvisServerRuntime::switch_workload(const std::string& name, std::string& error) {
    LOG_VERBOSE("switch_workload(\"%s\")", name.c_str());

    AkvisWorkload target;
    bool found = false;
    {
        std::lock_guard<std::mutex> lock(cfg_mtx);
        std::string resolved = name.empty() ? server_params.default_model : name;
        if (workloads.empty()) {
            // Old config without "models": only the Z-Image-Turbo compatibility name is accepted.
            found = resolved.empty() || resolved == "Z-Image-Turbo";
            if (!found) {
                error = "unknown model: " + resolved;
            }
        } else if (resolved.empty()) {
            target  = workloads.front();  // the default model is the first valid one
            found   = true;
        } else if (const AkvisWorkload* w = find_workload(resolved)) {
            target = *w;
            found  = true;
        } else {
            error = "unknown model: " + resolved;
        }
        if (found && current_model == target.name) {
            return true;  // already active, nothing to switch
        }
    }

    if (!found) {
        return false;
    }

    drop_context();  // blocks until the running generation finished
    {
        std::lock_guard<std::mutex> lock(cfg_mtx);
        current_model = target.name;
    }
    LOG_VERBOSE("current_model = %s", target.name.c_str());
    return true;
}

bool AkvisServerRuntime::reload_config(std::string& error) {
    (void)error;
    drop_context();
    if (server) {
        server->parse_config_and_args();
    }
    // The reloaded config may no longer contain the active workload; resolve lazily.
    {
        std::lock_guard<std::mutex> lock(cfg_mtx);
        if (!find_workload(current_model)) {
            current_model.clear();
        }
    }
    return true;
}

static sd_dgl_input_t tensor_input(const char* name, const sd_tensor_t* tensor) {
    sd_dgl_input_t input{};
    input.name         = name;
    input.kind         = SD_DGL_INPUT_TENSOR;
    input.value.tensor = tensor;
    return input;
}

std::vector<std::string> AkvisServerRuntime::generate_and_encode(const AkvisWorkload& workload,
                                                                 AkvisRoute route,
                                                                 AkvisGenerationParams& params,
                                                                 const AkvisDglParams& dgl_params,
                                                                 const std::string& output_format,
                                                                 int output_compression,
                                                                 AkvisJob* job,
                                                                 json& output_info,
                                                                 std::string& error_message) {
    std::vector<std::string> strings;

    std::lock_guard<std::mutex> lock(ctx_mtx);
    if (!ensure_context_locked(error_message)) {
        return strings;
    }

    DglProgressGuard progress_guard(ctx.get(), job);
    std::unique_ptr<JobCancellationMonitor> cancel_monitor;
    if (job) {
        cancel_monitor = std::make_unique<JobCancellationMonitor>(*job, [this]() { sd_dgl_ctx_cancel(ctx.get()); });
    }

    const bool is_ipa = route == AkvisRoute::SdxlIpAdapter;

    // Tensor inputs live for the whole call; sd_dgl_run() retains what it needs.
    std::vector<sd_dgl_input_t> inputs;
    AkvisTensorPtr ipa_reference;
    AkvisTensorPtr control_hint;

    if (is_ipa) {
        ipa_reference = akvis_image_tensor(params.ip_adapter_image.get());
        if (!ipa_reference) {
            error_message = "ip-adapter workload requires ip_adapter_image";
            return strings;
        }

        // Cached token projection: the vision encoder runs only on a cache miss. The cache
        // survives drop_context() because retained tensors outlive the context.
        const uint64_t key = ipa_cache_key(workload.ip_adapter, workload.clip_vision, ipa_reference.get());
        IpaTokenPair* tokens = nullptr;
        {
            std::lock_guard<std::mutex> cache_lock(ipa_cache_mtx);
            auto it = ipa_cache.find(key);
            if (it == ipa_cache.end()) {
                const std::string source = akvis_dgl::make_ipa_tokens_script(dgl_params);
                LOG_DEBUG("dgl source (%zu bytes):\n%s\n--- end of dgl source ---", source.size(), source.c_str());
                sd_dgl_input_t token_inputs[] = {tensor_input("reference", ipa_reference.get())};
                sd_dgl_result_t* result              = nullptr;
                auto st                              = sd_dgl_run(ctx.get(), source.c_str(), token_inputs, 1, &result);
                if (st != SD_STATUS_OK || !result) {
                    error_message = job && job->cancel_requested.load() ? "cancelled" : sd_dgl_error();
                    if (result) {
                        sd_dgl_result_free(result);
                    }
                    return strings;
                }
                const sd_dgl_value_t* root = sd_dgl_result_root(result);
                const sd_dgl_value_t* pos  = root ? sd_dgl_value_field(root, "positive") : nullptr;
                const sd_dgl_value_t* neg  = root ? sd_dgl_value_field(root, "negative") : nullptr;
                if (!pos || !neg || sd_dgl_value_kind(pos) != SD_DGL_VALUE_TENSOR ||
                    sd_dgl_value_kind(neg) != SD_DGL_VALUE_TENSOR) {
                    error_message = "ip-adapter token script returned no tensors";
                    sd_dgl_result_free(result);
                    return strings;
                }
                IpaTokenPair pair;
                pair.positive = sd_tensor_retain(sd_dgl_value_tensor(pos));
                pair.negative = sd_tensor_retain(sd_dgl_value_tensor(neg));
                sd_dgl_result_free(result);
                tokens = &ipa_cache.emplace(key, std::move(pair)).first->second;
            } else {
                tokens = &it->second;
            }
        }

        inputs.push_back(tensor_input("pos_tokens", tokens->positive));
        inputs.push_back(tensor_input("neg_tokens", tokens->negative));

        if (!workload.control_net.empty()) {
            control_hint = akvis_image_tensor(params.control_image.get());
            if (!control_hint) {
                error_message = "control-net workload requires control_image";
                return strings;
            }
            inputs.push_back(tensor_input("control_image", control_hint.get()));
        }
    }

    const int batch     = std::max(1, params.batch_count.value_or(1));
    const int64_t seed0 = dgl_params.seed;

    for (int i = 0; i < batch; ++i) {
        if (job && job->cancel_requested.load()) {
            error_message = "cancelled";
            return strings;
        }

        AkvisDglParams dp = dgl_params;
        dp.seed           = seed0 + i;

        std::string source;
        switch (route) {
            case AkvisRoute::Dit:
                source = akvis_dgl::make_dit_script(dp);
                break;
            case AkvisRoute::Sdxl:
                source = akvis_dgl::make_sdxl_script(dp);
                break;
            case AkvisRoute::SdxlIpAdapter:
                source = akvis_dgl::make_ipa_main_script(dp);
                break;
        }

        LOG_DEBUG("dgl source (%zu bytes):\n%s\n--- end of dgl source ---", source.size(), source.c_str());

        sd_dgl_result_t* result = nullptr;
        auto st                  = sd_dgl_run(ctx.get(), source.c_str(), inputs.data(), inputs.size(), &result);
        if (st != SD_STATUS_OK || !result) {
            error_message = job && job->cancel_requested.load() ? "cancelled" : sd_dgl_error();
            if (result) {
                sd_dgl_result_free(result);
            }
            return strings;
        }

        const sd_tensor_t* img = sd_dgl_result_tensor(result, "image");
        if (!img) {
            error_message = "script returned no image";
            sd_dgl_result_free(result);
            return strings;
        }

        // Borrowed view; encode_image_to_vector() copies before the result is freed.
        AkvisImage view = akvis_tensor_image_view(img);
        EncodedImageFormat encoded_format =
            output_format == "jpeg"   ? EncodedImageFormat::JPEG
            : output_format == "webp" ? EncodedImageFormat::WEBP
                                      : EncodedImageFormat::PNG;
        auto image_bytes = encode_image_to_vector(encoded_format,
                                                  view.data,
                                                  (int)view.width,
                                                  (int)view.height,
                                                  (int)view.channel,
                                                  "",
                                                  output_compression);
        if (image_bytes.empty()) {
            error_message = "the result could not be encoded";
            sd_dgl_result_free(result);
            return strings;
        }
        strings.push_back(base64_encode(image_bytes));

        output_info.push_back({{"index", i},
                               {"width", view.width},
                               {"height", view.height},
                               {"seed", dp.seed}});
        sd_dgl_result_free(result);
    }

    last_activity_ms.store(unix_timestamp_now_ms());
    return strings;
}

// ---- AkvisServer ----

AkvisServer* AkvisServer::instance_ = nullptr;

AkvisServer::AkvisServer(int argc, const char** argv, const char* config_path)
    : argc_(argc), argv_(argv), config_(config_path) {
    runtime_.server = this;
    runtime_.job_mgr = std::make_unique<AkvisJobManager>();
    // false keeps the pre-upstream behavior: the callback runs on the emitting thread.
    sd_set_log_callback(akvis_sd_log_cb, nullptr, false);
    parse_config_and_args();
    async_worker_ = std::thread(async_job_worker, std::ref(runtime_));
    if (instance_) {
        LOG_ERROR("AkvisServer - double create");
    }
    instance_ = this;
}

AkvisServer::~AkvisServer() {
    {
        std::lock_guard<std::mutex> lock(runtime_.job_mgr->mtx);
        runtime_.job_mgr->stop = true;
    }
    runtime_.job_mgr->cv.notify_all();
    if (async_worker_.joinable()) {
        async_worker_.join();
    }
    done_init();
    runtime_.drop_context();
    instance_ = nullptr;
}

void AkvisServer::parse_config(const std::string& path) {
    if (path.empty()) {
        return;
    }

    std::string text;
    {
        std::ifstream f(fs::u8path(path), std::ios_base::in);
        if (!f.is_open()) {
            LOG_ERROR("Error opening %s", path.c_str());
            return;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        text = ss.str();
    }

    json jcfg;
    try {
        jcfg = json::parse(text);
    } catch (std::exception& ex) {
        LOG_ERROR("parse_config() exception caught: %s", ex.what());
        return;
    } catch (...) {
        LOG_ERROR("parse_config() - unknown exception caught");
        return;
    }

    auto& sp = runtime_.server_params;

    // Server settings live in the "server" section; keys are accepted with or without "--".
    const json sec = jcfg.contains("server") && jcfg["server"].is_object() ? jcfg["server"] : json::object();
    auto find_key = [&sec](const char* name) -> const json* {
        if (sec.contains(name)) {
            return &sec[name];
        }
        std::string dashed = std::string("--") + name;
        if (sec.contains(dashed)) {
            return &sec[dashed];
        }
        return nullptr;
    };
    auto get_str  = [&](const char* name, std::string& out) {
        if (auto v = find_key(name); v && v->is_string()) out = v->get<std::string>();
    };
    auto get_bool = [&](const char* name, bool& out) {
        if (auto v = find_key(name); v && v->is_boolean()) out = v->get<bool>();
    };
    auto get_int  = [&](const char* name, int& out) {
        if (auto v = find_key(name); v && v->is_number_integer()) out = v->get<int>();
    };

    std::vector<std::string> known = {"listen-ip", "listen-port", "default-model", "delay-init", "free-after",
                                      "lora-model-dir", "max-vram", "mmap", "offload-to-cpu", "log-level"};
    for (auto& [k, v] : sec.items()) {
        std::string key = k.starts_with("--") ? k.substr(2) : k;
        if (std::find(known.begin(), known.end(), key) == known.end()) {
            LOG_ERROR("Unknown config parameter \"%s\" with value %s", k.c_str(), v.dump().c_str());
        }
    }

    get_str("listen-ip", sp.listen_ip);
    get_int("listen-port", sp.listen_port);
    get_str("default-model", sp.default_model);
    get_bool("delay-init", sp.delay_init);
    if (auto v = find_key("free-after"); v && v->is_number_integer()) {
        sp.free_after = v->get<int>();
    }
    get_str("lora-model-dir", sp.lora_model_dir);
    get_str("max-vram", sp.max_vram);
    get_bool("mmap", sp.mmap);
    get_bool("offload-to-cpu", sp.offload_to_cpu);
    if (auto v = find_key("log-level"); v && v->is_string()) {
        sd_log_level_t lvl = sp.log_level;
        if (parse_log_level(v->get<std::string>(), lvl)) {
            sp.log_level = lvl;
        } else {
            LOG_ERROR("invalid log level \"%s\" in config, must be one of [debug, verbose, info, warn, error]",
                      v->get<std::string>().c_str());
        }
    }

    std::vector<AkvisWorkload> workloads;
    if (jcfg.contains("models") && jcfg["models"].is_array()) {
        for (const auto& m : jcfg["models"]) {
            if (!m.is_object()) {
                continue;
            }
            AkvisWorkload w;
            w.name            = m.value("name", "");
            w.tag             = m.value("tag", "");
            w.family          = m.value("family", "");
            w.model           = m.value("model", "");
            w.vae             = m.value("vae", "");
            w.diffusion_model = m.value("diffusion-model", "");
            w.llm             = m.value("llm", "");
            w.clip_vision     = m.value("clip_vision", "");
            w.ip_adapter      = m.value("ip-adapter", "");
            w.control_net     = m.value("control-net", "");
            if (m.contains("constrains") && m["constrains"].is_object()) {
                w.constrains = m["constrains"];
            }
            if (m.contains("loras") && m["loras"].is_array()) {
                for (const auto& l : m["loras"]) {
                    if (l.is_string()) {
                        w.loras.push_back(l.get<std::string>());
                    }
                }
            }
            if (w.name.empty()) {
                continue;
            }
            workloads.push_back(std::move(w));
        }
    }

    {
        std::lock_guard<std::mutex> lock(runtime_.cfg_mtx);
        runtime_.json_cfg  = std::move(jcfg);
        runtime_.workloads = std::move(workloads);
    }
    runtime_.config_path = path;
}

void AkvisServer::parse_config_and_args() {
    auto& sp = runtime_.server_params;

    // AKVIS defaults, overridable by config.json.
    sp.max_vram   = "-0.5";
    log_level     = sp.log_level;
    log_color     = false;

    if (config_) {
        parse_config(config_);
    }
#if defined(__APPLE__)
    else {
        sp.models_root_path = "/Users/Shared/AKVIS/GenAI/models";
        parse_config("/Users/Shared/AKVIS/GenAI/models/config.json");
    }
#elif defined(__linux__)
    else {
        sp.models_root_path = "/var/lib/AKVIS/GenAI/models";
        parse_config("/var/lib/AKVIS/GenAI/models/config.json");
    }
#elif defined(_WIN32)
    else {
        // models-root-path comes from the registry; the config path may also live there.
        if (auto mr = win32_get_hklm_string(registry_key, L"models-root-path"); mr.has_value() && !mr->empty()) {
            sp.models_root_path = *mr;
        }
        if (!config_) {
            if (auto s = win32_get_hklm_string(registry_key, L"config"); s.has_value()) {
                parse_config(*s);
            } else if (!sp.models_root_path.empty()) {
                auto cfg = sp.models_root_path + "/config.json";
                if (fs::exists(fs::u8path(cfg))) {
                    LOG_DEBUG("config found in model-root-path");
                    parse_config(cfg);
                } else {
                    LOG_DEBUG("config not found at %s", cfg.c_str());
                }
            }
        }
    }
#else
#error Unexpected platform
#endif

    // Command line arguments override config.json values.
    if (!parse_cli_args(argc_, argv_, runtime_)) {
        print_cli_usage(argc_ > 0 && argv_ ? argv_[0] : "akvis-server");
        exit(1);
    }
    log_level = sp.log_level;

    fix_relative_paths();
    LOG_INFO("log_level = %s", log_level_name(log_level));
}

void AkvisServer::fix_relative_paths() {
    auto& sp = runtime_.server_params;
    fs::path mr = fs::u8path(sp.models_root_path);
    auto fix_rel = [mr](std::string& pathname) {
        if (!pathname.empty()) {
            fs::path p{fs::u8path(pathname)};
            if (p.is_relative()) {
                p = mr / p;
                LOG_DEBUG("%s => %s", pathname.c_str(), path_to_u8(p).c_str());
                pathname = path_to_u8(p);
            }
        }
    };
    fix_rel(sp.lora_model_dir);

    std::lock_guard<std::mutex> lock(runtime_.cfg_mtx);
    for (auto& w : runtime_.workloads) {
        fix_rel(w.model);
        fix_rel(w.vae);
        fix_rel(w.diffusion_model);
        fix_rel(w.llm);
        fix_rel(w.clip_vision);
        fix_rel(w.ip_adapter);
        fix_rel(w.control_net);
    }
}

void AkvisServer::initialize_ctx_async() {
    done_init();
    init_ = std::async(std::launch::async, [this]() {
        std::string error;
        if (!runtime_.ensure_context(error)) {
            LOG_ERROR("Exception caught in ensure_context(): %s", error.c_str());
        }
    });
}

void AkvisServer::done_init() {
    if (init_.valid()) {
        init_.get();
    }
}

void AkvisServer::stop(bool restart) {
    reloading = restart;
    server_.stop();
}

[[maybe_unused]] static void akv_signal_handler(int n) {
    LOG_ERROR("### signal_handler(%d)", n);
    if (auto p = AkvisServer::instance()) {
        p->stop();
    }
}

void AkvisServer::run() {
    const std::string version = std::string("stable-diffusion.cpp version ") + sd_version() + ", commit " + sd_commit();
    LOG_VERBOSE("version: %s", version.c_str());
    LOG_VERBOSE("%s", sd_get_system_info());

    server_.set_exception_handler([](const auto& req, auto& res, std::exception_ptr ep) {
        char buf[1024];
        try {
            std::rethrow_exception(ep);
        } catch (std::exception& e) {
            snprintf(buf, sizeof(buf), "Exception caught: %s", e.what());
        } catch (...) {
            strncpy(buf, "Unknown exception caught", std::size(buf));
        }
        res.status = 500;
        json err;
        err["error"]   = "server_error";
        err["message"] = buf;
        res.set_content(err.dump(), "application/json");
        LOG_ERROR("ERR: %s", buf);
    });

    server_.set_pre_routing_handler([](const httplib::Request& req, httplib::Response& res) {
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
        return httplib::Server::HandlerResponse::Unhandled;
    });

    std::string index_html;
#ifdef HAVE_INDEX_HTML
    index_html.assign(reinterpret_cast<const char*>(index_html_bytes), index_html_size);
#else
    index_html = "Stable Diffusion Server is running (AKVIS extensions enabled)";
#endif
    register_index_endpoints(server_, runtime_.server_params, index_html);
    register_sdcpp_api_endpoints(server_, runtime_);
    register_akvis_api_endpoints(server_, runtime_);

    server_.set_socket_options([](socket_t s) {
        httplib::detail::set_socket_opt(s, SOL_SOCKET, SO_REUSEADDR, 0);
    });

    std::thread t_clock([this]() {
        while (!exit_flag.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1000));
            // Idle-drop only when nothing is queued; the idle deadline itself is re-checked
            // under ctx_mtx inside drop_context_if_idle().
            const int free_after = runtime_.server_params.free_after.load();
            if (free_after > 0 && count_pending_jobs(*runtime_.job_mgr) == 0) {
                runtime_.drop_context_if_idle(int64_t(free_after) * 60 * 1000);
            }
        }
    });

#ifndef _WIN32
    std::signal(SIGINT, akv_signal_handler);
    std::signal(SIGTERM, akv_signal_handler);
#endif  // _WIN32

    do {
        reloading = false;

        LOG_INFO("listening on: %s:%d\n", runtime_.server_params.listen_ip.c_str(), runtime_.server_params.listen_port);
        if (!server_.bind_to_port(runtime_.server_params.listen_ip, runtime_.server_params.listen_port)) {
            LOG_ERROR("bind_to_port(%s:%d) failed",
                      runtime_.server_params.listen_ip.c_str(),
                      runtime_.server_params.listen_port);
            throw std::runtime_error("Error binding port: " + std::to_string(runtime_.server_params.listen_port));
        }
        if (!runtime_.server_params.delay_init) {
            LOG_INFO("Initializing...");
            initialize_ctx_async();
        }
        LOG_INFO("Listening...");
        server_.listen_after_bind();
        LOG_INFO("done listening%s", (reloading ? ", reloading..." : "."));
    } while (reloading);

    exit_flag = true;
    if (t_clock.joinable()) {
        t_clock.join();
    }
}