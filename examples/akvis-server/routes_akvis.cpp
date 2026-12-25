#include "routes.h"

#include <algorithm>
#include <cstring>
#include <regex>
#include <string_view>
#include <unordered_map>

#include "async_jobs.h"
#include "common/common.h"
#include "common/media_io.h"
#include "common/resource_owners.hpp"
#include "my_server.h"
#include "api/api.h"

namespace fs = std::filesystem;

static void report_error_json(httplib::Response& res, const std::string& msg) {
    res.status = 400;
    json err;
    err["error"] = msg;
    res.set_content(err.dump(), "application/json");
    LOG_ERROR("ERR: %s", msg.c_str());
}

static void report_server_error_json(httplib::Response& res, const std::string& msg) {
    res.status = 500;
    json err;
    err["error"]   = "server_error";
    err["message"] = msg;
    res.set_content(err.dump(), "application/json");
    LOG_ERROR("ERR: %s", msg.c_str());
}

static inline json j_opt_string(const std::string& s) {
    if (!s.empty())
        return json(s);
    else
        return json(nullptr);
}

json akvis_status(ServerRuntime& rt, const AsyncGenerationJob& job) {
    json j;
    auto& mgr      = *rt.async_job_manager;
    j["id"]        = job.id;
    j["start_pos"] = job.start_pos;
    j["queued"]    = as_string(std::chrono::system_clock::from_time_t(job.created_at / 1000));
    switch (job.status) {
        case AsyncJobStatus::Queued:
            j["state"] = "queued";
            j["pos"]   = -1;
            for (int i = 0, n = (int)mgr.queue.size(); i < n; ++i) {
                if (mgr.queue[i] == job.id) {
                    j["pos"] = i;
                    break;
                }
            }
            break;
        case AsyncJobStatus::Generating: {
            std::lock_guard<std::mutex> lock(job.progress_mutex);
            j["state"] = "run";
            j["stage"] = j_opt_string(job.progress.stage);
            j["p_step"] = 0;
            j["p_steps"] = 1;
            j["p_done"] = job.progress.completed;
            j["p_total"] = job.progress.total;
            j["detail"]  = j_opt_string(job.detail);
            j["started"] = as_string(std::chrono::system_clock::from_time_t(job.started_at / 1000));
            break;
        }
        case AsyncJobStatus::Cancelled:
        case AsyncJobStatus::Failed:
        case AsyncJobStatus::Completed:
            j["state"]     = "done";
            j["started"]   = as_string(std::chrono::system_clock::from_time_t(job.started_at / 1000));
            j["completed"] = as_string(std::chrono::system_clock::from_time_t(job.completed_at / 1000));
            if (job.status == AsyncJobStatus::Cancelled) {
                j["canceled"] = true;
            }
            if (job.status == AsyncJobStatus::Failed) {
                j["error_code"]    = job.error_code;
                j["error_message"] = job.error_message;
            }
            if (!job.detail.empty()) {
                j["detail"] = job.detail;
            }
            break;
        default:
            j["state"] = "unknown";
            break;
    }
    return j;
}

void register_akvis_api_endpoints(httplib::Server& svr, ServerRuntime& rt) {
    ServerRuntime* runtime = &rt;

    svr.Get("/akvis/v1/models", [runtime](const httplib::Request&, httplib::Response& res) {
        try {
            res.set_header("Cache-Control", "no-cache");
            if (runtime->svr_params->models_root_path.empty()) {
                report_error_json(res, "empty models root path");
                return;
            }

            auto models_list = [runtime](const std::string& subdir) {
                std::vector<std::string> res;
                auto dir = as_u8(runtime->svr_params->models_root_path + "/" + subdir);
                if (fs::exists(dir) && fs::is_directory(dir)) {
                    for (const auto& entry : fs::directory_iterator{dir}) {
                        if (entry.is_regular_file())
                            res.push_back(entry.path().filename().string());
                    }
                }
                return res;
            };
            json r;
            for (const char* s : {"control", "diff", "llm", "unet", "vae", "srgan", "ctrln", "ipa", "clipv"}) {
                auto x = models_list(s);
                if (!x.empty())
                    r[s] = x;
            }

            {
                json lr = json::array();
                std::lock_guard<std::mutex> lock(*runtime->lora_mutex);
                for (const auto& e : *runtime->lora_cache)
                    lr.push_back(e.path);
                if (!lr.empty())
                    r["lora"] = std::move(lr);
            }

            json c;
            auto fn = [&c](const char* tag, const std::string& fname) {
                if (!fname.empty())
                    c[tag] = as_string(fs::path(as_u8(fname)).filename().u8string());
            };
            fn("control", runtime->ctx_params->control_net_path);
            fn("diff", runtime->ctx_params->diffusion_model_path);
            fn("llm", runtime->ctx_params->llm_path);
            fn("srgan", runtime->ctx_params->esrgan_path);
            fn("unet", runtime->ctx_params->model_path);
            fn("vae", runtime->ctx_params->vae_path);
            fn("clipv", runtime->ctx_params->clip_vision_path);
            fn("ctrln", runtime->ctx_params->control_net_path);
            fn("ipa", runtime->ctx_params->ip_adapter_path);
            if (!c.empty())
                r["current"] = c;

            auto rs = r.dump();
            res.set_content(rs, "application/json");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    });

    svr.Get("/akvis/v1/status", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            res.set_header("Cache-Control", "no-cache");
            // LOG_DEBUG("status requested for all");

            AsyncJobManager& manager = *runtime->async_job_manager;
            std::lock_guard<std::mutex> lock(manager.mutex);

            json j;
            json r = json::array();
            for (const auto& [k, v] : manager.expired_jobs) {
                r.push_back(k);
            }
            j["expired"] = r;
            r.clear();
            for (const auto& x : manager.queue) {
                r.push_back(x);
            }
            j["queue"] = r;
            r.clear();

            json c = json::array();
            json d = json::array();
            json f = json::array();
            for (const auto& [k, v] : manager.jobs) {
                if (!v) {
                    continue;
                }
                switch (v->status) {
                    case AsyncJobStatus::Completed:
                        d.push_back(k);
                        break;
                    case AsyncJobStatus::Cancelled:
                        c.push_back(k);
                        break;
                    case AsyncJobStatus::Failed:
                        f.push_back(k);
                        break;
                    case AsyncJobStatus::Generating:
                        j["generation"] = k;
                        break;
                    case AsyncJobStatus::Queued:
                        break;
                    default:
                        break;
                }
            }
            j["failed"]    = f;
            j["completed"] = d;
            j["cancelled"] = c;

            auto rs = j.dump();
            res.set_content(rs, "application/json");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    });

    svr.Get("/akvis/v1/status/:id", [runtime](const httplib::Request& req, httplib::Response& res) {
        auto job_id              = req.path_params.at("id");
        AsyncJobManager& manager = *runtime->async_job_manager;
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
        res.set_content(akvis_status(*runtime, *it->second).dump(), "application/json");
    });

    svr.Get("/akvis/v1/cancel/:id", [runtime](const httplib::Request& req, httplib::Response& res) {
        auto job_id = req.path_params.at("id");
        runtime->sd_server->do_cancel(job_id, res);
    });

    svr.Get("/akvis/v1/reload", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            LOG_VERBOSE("/akvis/v1/reload called");
            res.set_header("Cache-Control", "no-cache");
            runtime->sd_server->drop_context();
            // LOG_DEBUG("reload: context dropped");
            runtime->sd_server->parse_config_and_args();
            // LOG_DEBUG("reload: config parsed");
            json r;
            r["result"] = "Context dropped, config reloaded";
            res.set_content(r.dump(), "application/json");
            // LOG_DEBUG("reload: reply filled");
            runtime->sd_server->stop(true);
            // LOG_DEBUG("reload: stop() called");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    });

    svr.Get("/akvis/v1/prepare", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            res.set_header("Cache-Control", "no-cache");
            runtime->sd_server->initialize_ctx();
            json r;
            r["result"] = "OK";
            res.set_content(r.dump(), "application/json");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    });

    svr.Get("/akvis/v1/free-resources", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            res.set_header("Cache-Control", "no-cache");
            runtime->sd_server->drop_context();
            json r;
            r["result"] = "OK";
            res.set_content(r.dump(), "application/json");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    });

    svr.Get("/akvis/v1/config", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            res.set_header("Cache-Control", "no-cache");
            res.set_content(runtime->sd_server->json_cfg.dump(), "application/json");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    });

    auto list_workloads = [runtime](std::string tag, httplib::Response& res) {
        try {
            //LOG_DEBUG("list workloads for tag \"%s\"", tag.c_str());
            res.set_header("Cache-Control", "no-cache");
            json j = json::array();
            auto ml = runtime->sd_server->json_cfg["models"];
            for ( const auto& m: ml ) {
                std::string t = m.contains("tag") ? m["tag"].get<std::string>() : std::string{};
                std::string n = m["name"];
                if (tag == t) {
                    j.push_back(n);
                }
            }
            res.set_content(j.dump(), "application/json");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    };

    svr.Get("/akvis/v1/workloads", [list_workloads]([[maybe_unused]] const httplib::Request& req, httplib::Response& res) {
        list_workloads( std::string{}, res );
    });

    svr.Get("/akvis/v1/workloads/:tag", [list_workloads](const httplib::Request& req, httplib::Response& res) {
        list_workloads(req.path_params.at("tag"), res);
    });
}
