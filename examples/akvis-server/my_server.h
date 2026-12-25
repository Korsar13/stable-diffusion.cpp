#pragma once

#include <httplib.h>
#include <json.hpp>
#include "stable-diffusion.h"
#include "runtime.h"

using json = nlohmann::json;

class SdServer {
public:
    SDSvrParams svr_params;
    SDContextParams ctx_params;
    SDGenerationParams default_gen_params;
    std::string default_model;

    std::mutex sd_mutex;
    std::mutex lora_mutex;
    std::mutex upscaler_mutex;
    std::vector<LoraEntry> lora_cache;
    std::vector<UpscalerEntry> upscaler_cache;
    ServerRuntime rt;
    std::thread async_worker;
    std::string current_model;

    httplib::Server svr;
    json json_cfg;

    int argc_           = 0;
    const char** argv_  = nullptr;
    const char* config_ = nullptr;
    std::future<void> init_;
    std::atomic<int> tick_count = 0;
    std::atomic_bool exit_flag  = false;
    std::atomic_bool reloading  = false;

    SdServer(int argc, const char** argv, const char* config_fn);
    ~SdServer();
    void set_akvis_defaults();
    void parse_config_and_args();
    std::vector<std::string> missing_models() const;
    void ensure_ctx();
    void initialize_ctx();
    void done_init();
    void drop_context();
    void stop(bool restart = false);
    int guess_upscale_factor() const;
//    static std::string gen_detail(const sd_img_gen_params_t& gp);
    static std::string gen_detail(const SDGenerationParams& gp);
    static int tile_tune(int src, double overlap);
//    void auto_tune_vae_tiling(sd_img_gen_params_t& img_gen_params);
    void do_cancel(const std::string& job_id, httplib::Response& res);
    void do_job_info(const std::string& job_id, httplib::Response& res);
    void run();

    json apply_constrains(const json& body, const std::string& model_name) const;
    bool switch_to_model(const std::string& model_name);

    static SdServer* instance() noexcept;

private:
    json model_json(std::string model_name) const;
    void parse_config(const char* json_filename);
    void parse_json_config(const json& jcfg);
    void fix_relative_paths();
    static SdServer* instance_;
};
