#pragma once

#include <httplib.h>
#include <json.hpp>
#include "stable-diffusion.h"
#include "runtime.h"

using json = nlohmann::json;

class AkvisServer {
public:
    AkvisServer(int argc, const char** argv, const char* config_path);
    ~AkvisServer();

    AkvisServerRuntime& runtime() noexcept { return runtime_; }

    void run();
    void stop(bool restart = false);

    // Used by /akvis/v1/reload and /akvis/v1/prepare.
    void parse_config_and_args();
    void initialize_ctx_async();
    void done_init();

    static AkvisServer* instance() noexcept { return instance_; }

private:
    void parse_config(const std::string& path);
    void fix_relative_paths();

    AkvisServerRuntime runtime_;
    std::thread async_worker_;
    httplib::Server server_;
    std::future<void> init_;

    int argc_           = 0;
    const char** argv_  = nullptr;
    const char* config_ = nullptr;

    std::atomic_bool exit_flag  = false;
    std::atomic_bool reloading  = false;

    static AkvisServer* instance_;
};