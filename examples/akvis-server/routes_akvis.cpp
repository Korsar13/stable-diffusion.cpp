#include "routes.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string_view>
#include <vector>

#include "async_jobs.h"
#include "my_server.h"
#include "vendor/log.h"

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

// Older Akvis clients poll /akvis/v1/status/:id and parse the pre-unification
// format (state = queued|run|done, pos, stage, p_done/p_total/p_step/p_steps).
// Keep those fields alongside the current ones so both client generations work.
static void add_legacy_status_fields(json& j, const AkvisJob& job) {
    const std::string status = j.value("status", std::string{});
    if (status == "queued") {
        j["state"] = "queued";
        j["pos"]   = std::max(0, j.value("queue_position", 1) - 1);
    } else if (status == "generating") {
        j["state"]   = "run";
        j["p_step"]  = 0;
        j["p_steps"] = 1;
        std::lock_guard<std::mutex> lock(job.progress_mutex);
        // всегда строка: легаси-клиенты отдают stage прямо в fromStdString/get<std::string> и падают на null
        j["stage"]   = job.progress.stage;
        j["p_done"]  = job.progress.completed;
        j["p_total"] = job.progress.total;
        if (!job.detail.empty()) {
            j["detail"] = job.detail;
        }
    } else {
        j["state"] = "done";
        if (status == "cancelled") {
            j["canceled"] = true;
        } else if (status == "failed") {
            j["error_code"]    = job.error_code;
            j["error_message"] = job.error_message;
        }
        if (!job.detail.empty()) {
            j["detail"] = job.detail;
        }
    }
}

void register_akvis_api_endpoints(httplib::Server& svr, AkvisServerRuntime& runtime) {
    AkvisServerRuntime* rt = &runtime;

    svr.Get("/akvis/v1/models", [rt](const httplib::Request&, httplib::Response& res) {
        try {
            res.set_header("Cache-Control", "no-cache");
            if (rt->server_params.models_root_path.empty()) {
                report_error_json(res, "empty models root path");
                return;
            }

            auto models_list = [rt](const std::string& subdir) {
                std::vector<std::string> res;
                auto dir = fs::u8path(rt->server_params.models_root_path + "/" + subdir);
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

            // LoRA files are scanned live; no cache to invalidate on reload.
            // lora_model_dir may already be absolute after fix_relative_paths().
            if (!rt->server_params.lora_model_dir.empty()) {
                fs::path lora_dir = fs::u8path(rt->server_params.lora_model_dir);
                if (lora_dir.is_relative()) {
                    lora_dir = fs::u8path(rt->server_params.models_root_path) / lora_dir;
                }
                std::vector<std::string> lr;
                if (fs::exists(lora_dir) && fs::is_directory(lora_dir)) {
                    for (const auto& entry : fs::directory_iterator{lora_dir}) {
                        if (entry.is_regular_file())
                            lr.push_back(entry.path().filename().string());
                    }
                }
                if (!lr.empty())
                    r["lora"] = std::move(lr);
            }

            json c;
            auto fn = [&c](const char* tag, const std::string& fname) {
                if (!fname.empty())
                    c[tag] = path_to_u8(fs::u8path(fname).filename());
            };
            {
                std::lock_guard<std::mutex> lock(rt->cfg_mtx);
                const AkvisWorkload* w = rt->find_workload(rt->current_model);
                if (w) {
                    fn("model", w->model);
                    fn("diff", w->diffusion_model);
                    fn("llm", w->llm);
                    fn("vae", w->vae);
                    fn("clipv", w->clip_vision);
                    fn("ctrln", w->control_net);
                    fn("ipa", w->ip_adapter);
                }
            }
            if (!c.empty())
                r["current"] = c;

            res.set_content(r.dump(), "application/json");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    });

    svr.Get("/akvis/v1/status", [rt](const httplib::Request&, httplib::Response& res) {
        try {
            res.set_header("Cache-Control", "no-cache");

            AkvisJobManager& manager = *rt->job_mgr;
            std::lock_guard<std::mutex> lock(manager.mtx);

            json j;
            // Expired jobs are removed from the queue outright; the field is kept
            // empty for response-shape compatibility.
            j["expired"] = json::array();

            json r = json::array();
            for (const auto& job : manager.jobs) {
                if (job->status == AkvisJobStatus::Queued) {
                    r.push_back(job->id);
                }
            }
            j["queue"] = r;

            json c = json::array();
            json d = json::array();
            json f = json::array();
            for (const auto& job : manager.jobs) {
                switch (job->status) {
                    case AkvisJobStatus::Completed:
                        d.push_back(job->id);
                        break;
                    case AkvisJobStatus::Cancelled:
                        c.push_back(job->id);
                        break;
                    case AkvisJobStatus::Failed:
                        f.push_back(job->id);
                        break;
                    case AkvisJobStatus::Generating:
                        j["generation"] = job->id;
                        break;
                    case AkvisJobStatus::Queued:
                        break;
                    default:
                        break;
                }
            }
            j["failed"]    = f;
            j["completed"] = d;
            j["cancelled"] = c;

            res.set_content(j.dump(), "application/json");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    });

    svr.Get("/akvis/v1/status/:id", [rt](const httplib::Request& req, httplib::Response& res) {
        auto job_id              = req.path_params.at("id");
        AkvisJobManager& manager = *rt->job_mgr;
        std::lock_guard<std::mutex> lock(manager.mtx);
        purge_expired_jobs(manager);
        auto job = manager.job_by_id(job_id);
        if (!job) {
            res.status = 404;
            res.set_content(R"({"error":"job not found"})", "application/json");
            return;
        }

        res.status = 200;
        json j = make_async_job_json(manager, *job);
        add_legacy_status_fields(j, *job);
        res.set_content(j.dump(), "application/json");
    });

    svr.Get("/akvis/v1/cancel/:id", [rt](const httplib::Request& req, httplib::Response& res) {
        auto job_id = req.path_params.at("id");
        do_cancel_job(*rt->job_mgr, job_id, res);
    });

    svr.Post("/akvis/v1/img_gen", [rt](const httplib::Request& req, httplib::Response& res) {
        handle_img_gen_request(*rt, req, res);
    });

    svr.Get(R"(/akvis/v1/jobs/([A-Za-z0-9_\.\-]+))", [rt](const httplib::Request& req, httplib::Response& res) {
        AkvisJobManager& manager = *rt->job_mgr;
        std::lock_guard<std::mutex> lock(manager.mtx);
        purge_expired_jobs(manager);

        std::string job_id = req.matches[1];
        auto job           = manager.job_by_id(job_id);
        if (!job) {
            res.status = 404;
            res.set_content(R"({"error":"job not found"})", "application/json");
            return;
        }

        res.status = 200;
        res.set_content(make_async_job_json(manager, *job).dump(), "application/json");
    });

    svr.Get("/akvis/v1/reload", [rt](const httplib::Request&, httplib::Response& res) {
        try {
            LOG_VERBOSE("/akvis/v1/reload called");
            res.set_header("Cache-Control", "no-cache");
            std::string error;
            rt->reload_config(error);
            json r;
            r["result"] = "Context dropped, config reloaded";
            res.set_content(r.dump(), "application/json");
            // Rebind on the next loop iteration; the job queue is untouched.
            if (rt->server) {
                rt->server->stop(true);
            }
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    });

    svr.Get("/akvis/v1/prepare", [rt](const httplib::Request&, httplib::Response& res) {
        try {
            res.set_header("Cache-Control", "no-cache");
            if (rt->server) {
                rt->server->initialize_ctx_async();
            }
            json r;
            r["result"] = "OK";
            res.set_content(r.dump(), "application/json");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    });

    svr.Get("/akvis/v1/free-resources", [rt](const httplib::Request&, httplib::Response& res) {
        try {
            res.set_header("Cache-Control", "no-cache");
            rt->drop_context();
            json r;
            r["result"] = "OK";
            res.set_content(r.dump(), "application/json");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    });

    svr.Get("/akvis/v1/config", [rt](const httplib::Request&, httplib::Response& res) {
        try {
            res.set_header("Cache-Control", "no-cache");
            json cfg;
            {
                std::lock_guard<std::mutex> lock(rt->cfg_mtx);
                cfg = rt->json_cfg;
            }
            res.set_content(cfg.dump(), "application/json");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    });

    auto list_workloads = [rt](std::string tag, httplib::Response& res) {
        try {
            res.set_header("Cache-Control", "no-cache");
            json j = json::array();
            std::lock_guard<std::mutex> lock(rt->cfg_mtx);
            for (const auto& m : rt->workloads) {
                if (tag == m.tag) {
                    j.push_back(m.name);
                }
            }
            res.set_content(j.dump(), "application/json");
        } catch (const std::exception& e) {
            report_server_error_json(res, e.what());
        }
    };

    svr.Get("/akvis/v1/workloads", [list_workloads]([[maybe_unused]] const httplib::Request& req, httplib::Response& res) {
        list_workloads(std::string{}, res);
    });

    svr.Get("/akvis/v1/workloads/:tag", [list_workloads](const httplib::Request& req, httplib::Response& res) {
        list_workloads(req.path_params.at("tag"), res);
    });
}