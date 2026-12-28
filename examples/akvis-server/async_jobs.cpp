#include "async_jobs.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <random>
#include <sstream>
#include <thread>

#include "httplib.h"
#include "vendor/gen_params.h"
#include "vendor/log.h"
#include "vendor/media_io.h"
#include "vendor/resource_owners.hpp"

namespace fs = std::filesystem;

const char* async_job_status_name(AkvisJobStatus status) {
    switch (status) {
        case AkvisJobStatus::Queued:
            return "queued";
        case AkvisJobStatus::Generating:
            return "generating";
        case AkvisJobStatus::Completed:
            return "completed";
        case AkvisJobStatus::Failed:
            return "failed";
        case AkvisJobStatus::Cancelled:
            return "cancelled";
        default:
            return "failed";
    }
}

std::shared_ptr<AkvisJob> AkvisJobManager::job_by_id(const std::string& id) {
    auto it = jobs.find(id);
    return it == jobs.end() ? nullptr : it->second;
}

void purge_expired_jobs(AkvisJobManager& manager) {
    const int64_t now = unix_timestamp_now_ms();

    for (auto it = manager.expired_jobs.begin(); it != manager.expired_jobs.end();) {
        if (it->second <= now) {
            it = manager.expired_jobs.erase(it);
        } else {
            ++it;
        }
    }

    for (auto it = manager.jobs.begin(); it != manager.jobs.end();) {
        const auto& job = it->second;
        if (job->completed_at == 0) {
            ++it;
            continue;
        }

        int64_t ttl_seconds = job->status == AkvisJobStatus::Completed
                                  ? manager.completed_ttl_seconds
                                  : manager.failed_ttl_seconds;
        if (now - job->completed_at >= ttl_seconds * 1000) {
            manager.expired_jobs[job->id] = now + std::max<int64_t>(ttl_seconds, 60) * 1000;
            it                            = manager.jobs.erase(it);
        } else {
            ++it;
        }
    }
}

size_t count_pending_jobs(const AkvisJobManager& manager) {
    size_t pending = 0;
    for (const auto& entry : manager.jobs) {
        if (entry.second->status == AkvisJobStatus::Queued ||
            entry.second->status == AkvisJobStatus::Generating) {
            ++pending;
        }
    }
    return pending;
}

void akvis_update_progress(AkvisJob& job,
                           const char* stage,
                           const char* detail,
                           int sample_pass,
                           int64_t completed,
                           int64_t total,
                           const char* unit) {
    std::lock_guard<std::mutex> lock(job.progress_mutex);
    auto& progress = job.progress;
    if (sample_pass < 0) {
        sample_pass = progress.sample_pass;
    }
    if (progress.stage != stage || progress.detail != detail || progress.sample_pass != sample_pass) {
        progress.stage_started = std::chrono::steady_clock::now();
    }
    progress.stage       = stage;
    progress.detail      = detail;
    progress.sample_pass = sample_pass;
    progress.completed   = completed;
    progress.total       = total;
    progress.unit        = unit;
}

void akvis_finish_job_progress(AkvisJob& job) {
    std::lock_guard<std::mutex> lock(job.progress_mutex);
    job.progress.finished = std::chrono::steady_clock::now();
}

bool cancel_queued_job(AkvisJobManager& manager, AkvisJob& job) {
    auto new_end = std::remove(manager.queue.begin(), manager.queue.end(), job.id);
    if (new_end == manager.queue.end()) {
        return false;
    }

    manager.queue.erase(new_end, manager.queue.end());
    job.cancel_requested.store(true);
    job.status       = AkvisJobStatus::Cancelled;
    job.completed_at = unix_timestamp_now_ms();
    job.result_images_b64.clear();
    job.result_parameters = json(nullptr);
    job.error_code        = "cancelled";
    job.error_message     = "job cancelled by client";
    akvis_finish_job_progress(job);
    return true;
}

json make_async_job_json(const AkvisJobManager& manager, const AkvisJob& job) {
    json result;
    result["id"]               = job.id;
    result["kind"]             = "img_gen";
    result["status"]           = async_job_status_name(job.status);
    result["cancel_requested"] = job.cancel_requested.load();
    result["created"]          = job.created_at;
    result["started"]          = job.started_at == 0 ? json(nullptr) : json(job.started_at);
    result["completed"]        = job.completed_at == 0 ? json(nullptr) : json(job.completed_at);
    result["queue_position"]   = 0;

    {
        std::lock_guard<std::mutex> lock(job.progress_mutex);
        const auto& progress = job.progress;
        const auto end       = progress.finished == std::chrono::steady_clock::time_point{}
                                   ? std::chrono::steady_clock::now()
                                   : progress.finished;
        result["progress"]   = {
            {"stage", progress.stage},
            {"detail", progress.detail},
            {"pass", progress.sample_pass},
            {"completed", progress.total > 0 ? json(progress.completed) : json(nullptr)},
            {"total", progress.total > 0 ? json(progress.total) : json(nullptr)},
            {"unit", progress.unit.empty() ? json(nullptr) : json(progress.unit)},
            {"stage_elapsed_ms", std::chrono::duration_cast<std::chrono::milliseconds>(end - progress.stage_started).count()},
            {"elapsed_ms", job.started_at == 0 ? 0 : std::max<int64_t>(0, (job.completed_at == 0 ? unix_timestamp_now_ms() : job.completed_at) - job.started_at)},
        };
    }

    if (job.status == AkvisJobStatus::Queued) {
        size_t position = 1;
        for (const auto& queued_id : manager.queue) {
            if (queued_id == job.id) {
                result["queue_position"] = position;
                break;
            }
            ++position;
        }
    }

    if (job.status == AkvisJobStatus::Completed) {
        json images = json::array();
        for (size_t i = 0; i < job.result_images_b64.size(); ++i) {
            json info = nullptr;
            if (job.result_parameters.is_array() && i < job.result_parameters.size()) {
                info = job.result_parameters[i];
            }
            images.push_back({{"index", i}, {"b64_json", job.result_images_b64[i]}, {"generation_info", info}});
        }
        result["result"] = {
            {"output_format", job.output_format},
            {"images", images},
        };
        result["error"] = nullptr;
    } else if (job.status == AkvisJobStatus::Failed ||
               job.status == AkvisJobStatus::Cancelled) {
        result["result"] = nullptr;
        result["error"]  = {
            {"code",
             job.error_code.empty()
                 ? (job.status == AkvisJobStatus::Cancelled ? "cancelled" : "generation_failed")
                 : job.error_code},
            {"message", job.error_message},
        };
    } else {
        result["result"] = nullptr;
        result["error"]  = nullptr;
    }

    return result;
}

void do_cancel_job(AkvisJobManager& manager, const std::string& job_id, httplib::Response& res) {
    std::lock_guard<std::mutex> lock(manager.mtx);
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
    if (job.status == AkvisJobStatus::Queued) {
        if (!cancel_queued_job(manager, job)) {
            res.status = 409;
            res.set_content(R"({"error":"job queue state changed before cancellation"})", "application/json");
            return;
        }
        res.status = 200;
        res.set_content(make_async_job_json(manager, job).dump(), "application/json");
        return;
    }

    if (job.status == AkvisJobStatus::Generating) {
        // The worker polls this flag and requests cooperative DGL cancellation.
        job.cancel_requested.store(true);
    }

    res.status = 200;
    res.set_content(make_async_job_json(manager, job).dump(), "application/json");
}

AkvisAddJobResult akvis_add_job(AkvisServerRuntime& runtime,
                                AkvisImageGenRequest&& request,
                                std::shared_ptr<AkvisJob>& job_out) {
    AkvisJobManager& manager = *runtime.job_mgr;
    std::lock_guard<std::mutex> lock(manager.mtx);
    purge_expired_jobs(manager);

    if (manager.jobs.count(request.id)) {
        return AkvisAddJobResult::DuplicateId;
    }
    if (count_pending_jobs(manager) >= manager.max_pending_jobs) {
        return AkvisAddJobResult::QueueFull;
    }

    auto job           = std::make_shared<AkvisJob>();
    job->id            = request.id;
    job->start_pos     = (int)manager.queue.size();
    job->req           = std::move(request);
    manager.jobs[job->id] = job;
    manager.queue.push_back(job->id);
    manager.cv.notify_one();
    job_out = std::move(job);
    return AkvisAddJobResult::Ok;
}

bool handle_img_gen_request(AkvisServerRuntime& runtime,
                            const httplib::Request& req,
                            httplib::Response& res,
                            const std::string& poll_url) {
    try {
        if (req.body.empty()) {
            res.status = 400;
            res.set_content(R"({"error":"empty body"})", "application/json");
            return true;
        }

        const std::string id = req_id(req);
        if (id.empty()) {
            res.status = 400;
            res.set_content(R"({"error":"missing Akvis-Request-ID header"})", "application/json");
            return true;
        }

        AkvisImageGenRequest request;
        request.id       = id;
        request.req_body = req.body;

        std::shared_ptr<AkvisJob> job;
        switch (akvis_add_job(runtime, std::move(request), job)) {
            case AkvisAddJobResult::Ok:
                break;
            case AkvisAddJobResult::DuplicateId:
                res.status = 409;
                res.set_content(R"({"error":"duplicate Akvis-Request-ID"})", "application/json");
                return true;
            case AkvisAddJobResult::QueueFull:
                res.status = 429;
                res.set_content(R"({"error":"job queue is full"})", "application/json");
                return true;
        }

        json out;
        out["id"]       = job->id;
        out["kind"]     = "img_gen";
        out["status"]   = async_job_status_name(job->status);
        out["created"]  = job->created_at;
        out["poll_url"] = poll_url + job->id;

        res.status = 202;
        res.set_content(out.dump(), "application/json");
    } catch (const json::parse_error& e) {
        res.status = 400;
        res.set_content(json({{"error", "invalid json"}, {"message", e.what()}}).dump(), "application/json");
    } catch (const std::exception& e) {
        res.status = 500;
        res.set_content(json({{"error", "server_error"}, {"message", e.what()}}).dump(), "application/json");
    }
    return true;
}

namespace {

// Parses the stored request body, switches workloads and runs one generation.
bool execute_akvis_job(AkvisServerRuntime& runtime,
                       AkvisJob& job,
                       std::vector<std::string>& output_images,
                       json& output_info,
                       std::string& error_message) {
    if (job.cancel_requested.load()) {
        error_message = "cancelled";
        return false;
    }

    json body;
    try {
        body = json::parse(job.req.req_body);
    } catch (...) {
        error_message = "invalid request body";
        return false;
    }
    if (!body.is_object()) {
        error_message = "request body must be a JSON object";
        return false;
    }

    const std::string model_name = body.value("model-name", "");

    if (!runtime.switch_workload(model_name, error_message)) {
        return false;
    }

    std::string current_model;
    {
        std::lock_guard<std::mutex> lock(runtime.cfg_mtx);
        current_model = runtime.current_model;
    }
    AkvisWorkload workload = runtime.get_workload(current_model);
    if (workload.name.empty()) {
        error_message = "no model configured";
        return false;
    }

    const json constrained = runtime.apply_constrains(body, current_model);

    AkvisGenerationParams params;
    const auto resolve_lora = [&runtime](const std::string& path) -> std::string {
        if (path.empty()) {
            return {};
        }
        fs::path p{fs::u8path(path)};
        if (p.is_absolute() || runtime.server_params.lora_model_dir.empty()) {
            return path;
        }
        return path_to_u8(fs::u8path(runtime.server_params.lora_model_dir) / p);
    };
    if (!params.from_json_str(constrained.dump(), resolve_lora)) {
        error_message = "invalid request body";
        return false;
    }

    const AkvisRoute route = akvis_route_for(workload);
    if (route == AkvisRoute::Dit &&
        (workload.diffusion_model.empty() || workload.llm.empty() || workload.vae.empty())) {
        error_message = "DiT workload requires diffusion-model, llm and vae";
        return false;
    }

    AkvisDglParams dp;
    dp.checkpoint      = workload.model;
    dp.vae_path        = workload.resolved_vae();
    dp.diffusion_model = workload.diffusion_model;
    dp.llm             = workload.llm;
    dp.clip_vision     = workload.clip_vision;
    dp.ip_adapter      = workload.ip_adapter;
    dp.control_net     = workload.control_net;
    dp.family          = workload.family;

    dp.prompt          = params.prompt;
    dp.negative_prompt = params.negative_prompt;
    dp.zero_negative   = route != AkvisRoute::Dit && params.negative_prompt.empty();

    int64_t seed;
    if (params.seed && *params.seed >= 0) {
        seed = *params.seed;
    } else {
        std::random_device rd;
        seed = rd();
    }
    dp.seed      = seed;
    dp.width     = params.width.value_or(1024);
    dp.height    = params.height.value_or(1024);
    dp.steps     = params.sample_params.sample_steps.value_or(route == AkvisRoute::Dit ? 8 : 20);
    dp.cfg_scale = params.sample_params.guidance.txt_cfg.value_or(1.0f);
    dp.method    = params.sample_params.sample_method.value_or("euler");
    dp.scheduler = params.sample_params.scheduler.value_or("discrete");
    dp.rng_type  = "cpu";

    // VAE tiling is always on; zero tile sizes mean auto-computed.
    dp.tile_size_w    = params.vae_tiling_params.tile_size_w.value_or(0);
    dp.tile_size_h    = params.vae_tiling_params.tile_size_h.value_or(0);
    dp.target_overlap = params.vae_tiling_params.target_overlap.value_or(0.125f);

    dp.ip_adapter_strength = params.ip_adapter_strength.value_or(1.0f);
    dp.control_strength    = params.control_strength.value_or(1.0f);
    for (const auto& [path, multiplier] : params.lora_map) {
        dp.loras.emplace_back(path, static_cast<double>(multiplier));
    }
    dp.offload_to_cpu = runtime.server_params.offload_to_cpu;

    job.output_format = normalize_output_format(body.value("output_format", "png"));
    job.output_compression = body.value("output_compression", 100);
    {
        const auto formats = supported_img_output_formats(true);
        if (std::find(formats.begin(), formats.end(), job.output_format) == formats.end()) {
            error_message = "unsupported output_format: " + job.output_format;
            return false;
        }
    }

    job.detail = std::to_string(params.batch_count.value_or(1)) + "x[" +
                 std::to_string(dp.width) + "x" + std::to_string(dp.height) + ";" +
                 std::to_string(dp.steps) + "]";

    akvis_update_progress(job, "executing");
    output_images = runtime.generate_and_encode(workload,
                                                route,
                                                params,
                                                dp,
                                                job.output_format,
                                                job.output_compression,
                                                &job,
                                                output_info,
                                                error_message);
    if (job.cancel_requested.load()) {
        error_message = "cancelled";
        return false;
    }
    if (output_images.empty() && error_message.empty()) {
        error_message = "generation returned no results";
        return false;
    }
    return !output_images.empty();
}

}  // namespace

void async_job_worker(AkvisServerRuntime& runtime) {
    AkvisJobManager& manager = *runtime.job_mgr;

    while (true) {
        std::shared_ptr<AkvisJob> job;
        {
            std::unique_lock<std::mutex> lock(manager.mtx);
            manager.cv.wait(lock, [&]() { return manager.stop || !manager.queue.empty(); });

            if (manager.stop && manager.queue.empty()) {
                break;
            }

            purge_expired_jobs(manager);
            if (manager.queue.empty()) {
                continue;
            }

            const std::string job_id = manager.queue.front();
            manager.queue.pop_front();

            auto it = manager.jobs.find(job_id);
            if (it == manager.jobs.end()) {
                continue;
            }

            job             = it->second;
            job->status     = AkvisJobStatus::Generating;
            job->started_at = unix_timestamp_now_ms();
            akvis_update_progress(*job, "waiting");
        }

        std::vector<std::string> output_images;
        json output_info;
        std::string error_message;
        const bool ok = execute_akvis_job(runtime, *job, output_images, output_info, error_message);

        {
            std::lock_guard<std::mutex> lock(manager.mtx);
            auto it = manager.jobs.find(job->id);
            if (it == manager.jobs.end()) {
                continue;
            }

            job->completed_at = unix_timestamp_now_ms();
            akvis_finish_job_progress(*job);
            if (job->cancel_requested.load()) {
                job->status        = AkvisJobStatus::Cancelled;
                job->error_code    = "cancelled";
                job->error_message = "job cancelled by client";
            } else if (ok) {
                job->status             = AkvisJobStatus::Completed;
                job->result_images_b64  = std::move(output_images);
                job->result_parameters  = std::move(output_info);
                job->error_code.clear();
                job->error_message.clear();
            } else {
                job->status            = AkvisJobStatus::Failed;
                job->error_code        = "generation_failed";
                job->error_message     = error_message.empty() ? "unknown generation error" : error_message;
                job->result_images_b64.clear();
                job->result_parameters = json(nullptr);
            }
            runtime.last_activity_ms.store(unix_timestamp_now_ms());
        }
    }
}