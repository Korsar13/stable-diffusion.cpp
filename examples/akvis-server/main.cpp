#include <cstdlib>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "my_server.h"
#include "vendor/log.h"

#ifdef HAVE_INDEX_HTML
#include "frontend/dist/gen_index_html.h"
#endif

#include "Kernel/CrashReporter.h"
#if defined(_WIN32)
#include "Kernel/info.h"
#include "WinService/WinService.h"
#include "svc_msg.h"
#include "win32utils.h"
#endif

namespace fs = std::filesystem;

#ifdef _WIN32
static const bool is_service            = Akvis::is_run_as_windows_service();
static constexpr wchar_t service_name[] = L"AkvisGenAI";

class SdService : public ServiceLite {
public:
    SdService(int argc, const char** argv, const char* config_filename)
        : ServiceLite(service_name), server(argc, argv, config_filename) {
        //
        log_fn = &event_print;
    }

    void do_work() override {
        try {
            write_info_event(L"Starting server");
            server.run();
        } catch (std::exception& ex) {
            LOG_ERROR("ServerState.run() exception caught: {%s}", ex.what());
            set_status(SERVICE_STOPPED, 1);
        }
    }

    void on_start([[maybe_unused]] int argc, [[maybe_unused]] const wchar_t* argv[]) override {
        // write_info_event( widen( fmt::format( "Starting service on {:s}", state.address() ) ).c_str() );
    }

    void on_stop() override {
        stop_server();
    }

    void on_shutdown() override {
        stop_server();
    }

    void stop_server() {
        server.stop();
        write_info_event(L"Stopping server");
        auto t0 = std::chrono::system_clock::now();
        while (server.runtime().ctx) {
            if (std::chrono::system_clock::now() - t0 > std::chrono::seconds(5))
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

    static void event_print(enum sd_log_level_t level, const char* log, enum sd_log_level_t min_level, [[maybe_unused]] bool color) {
        if (!log || !*log || level < min_level)
            return;

        auto w = widen(log);
        switch (level) {
            default:
            case SD_LOG_DEBUG:
            case SD_LOG_VERBOSE:
            case SD_LOG_INFO:
                write_info_event(w.c_str());
                break;
            case SD_LOG_WARN:
                write_warning_event(w.c_str());
                break;
            case SD_LOG_ERROR:
                write_error_event(w.c_str());
                break;
        }
    }

private:
    AkvisServer server;
};

#else
static constexpr bool is_service = false;
#endif  // _WIN32

const char* extract_config_from_args(int& argc, const char** argv) {
    for (int i = 0; i < argc; ++i) {
        if (argv[i] == std::string_view{"--config"} && (i + 1 < argc)) {
            const char* res = argv[i + 1];
            i += 2;
            for (; i < argc; ++i) {
                argv[i - 2] = argv[i];
            }
            argc -= 2;
            return res;
        }
    }
    return nullptr;
}

int main(int argc, const char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--version") {
        std::cout << "stable-diffusion.cpp version " << sd_version() << ", commit " << sd_commit() << "\n";
        return 0;
    }

    Akvis::CrashReporter cr;

    //ggml_backend_load_all_once();

    try {
        const char* config_filename = extract_config_from_args(argc, argv);
#ifdef _WIN32
        if (is_service) {
            SdService service(argc, argv, config_filename);
            service.run();
            return service.exit_code();
        }
#endif  // _WIN32

        AkvisServer server(argc, argv, config_filename);
        server.run();
    } catch (std::exception& ex) {
        LOG_ERROR("Exception caught: %s", ex.what());
        return 1;
    } catch (...) {
        LOG_ERROR("Unknown exception caught");
        return 1;
    }

    return 0;
}
