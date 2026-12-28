#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "runtime.h"

namespace httplib { struct Request; struct Response; }

enum class AkvisJobStatus {
    Queued,
    Generating,
    Completed,
    Failed,
    Cancelled,
};

const char* async_job_status_name(AkvisJobStatus status);

struct AkvisJobProgress {
    std::string stage = "queued";
    std::string detail;
    std::string unit;
    int sample_pass   = 0;
    int64_t completed = 0;
    int64_t total     = 0;
    std::chrono::steady_clock::time_point finished{};
    std::chrono::steady_clock::time_point stage_started = std::chrono::steady_clock::now();
};

struct AkvisJob {
    std::string id;       // Akvis-Request-ID
    std::string detail;
    int start_pos         = 0;  // pending count at enqueue time
    AkvisJobStatus status = AkvisJobStatus::Queued;
    std::atomic<bool> cancel_requested{false};
    int64_t created_at   = unix_timestamp_now_ms();
    int64_t started_at   = 0;
    int64_t completed_at = 0;
    AkvisImageGenRequest req;
    std::string output_format     = "png";
    int output_compression        = 100;
    std::vector<std::string> result_images_b64;
    json result_parameters;  // echo of the effective generation parameters
    std::string error_code;
    std::string error_message;
    std::condition_variable cv_done;
    mutable std::mutex progress_mutex;
    AkvisJobProgress progress;
};

class AkvisJobManager {
public:
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::string> queue;  // job ids, front runs first
    std::unordered_map<std::string, std::shared_ptr<AkvisJob>> jobs;
    std::unordered_map<std::string, int64_t> expired_jobs;  // id -> expiry timestamp (ms)
    bool stop                     = false;
    size_t max_pending_jobs       = 64;
    int64_t completed_ttl_seconds = 600;
    int64_t failed_ttl_seconds    = 600;

    std::shared_ptr<AkvisJob> job_by_id(const std::string& id);
};

void purge_expired_jobs(AkvisJobManager& manager);
size_t count_pending_jobs(const AkvisJobManager& manager);
bool cancel_queued_job(AkvisJobManager& manager, AkvisJob& job);
json make_async_job_json(const AkvisJobManager& manager, const AkvisJob& job);

// Progress updates; safe from the DGL progress callback thread (which is the worker itself).
void akvis_update_progress(AkvisJob& job,
                           const char* stage,
                           const char* detail = "",
                           int sample_pass    = -1,
                           int64_t completed  = 0,
                           int64_t total      = 0,
                           const char* unit   = "");
void akvis_finish_job_progress(AkvisJob& job);

// Shared cancellation handler for /akvis/v1/cancel/:id and /sdcpp/v1/jobs/:id/cancel.
void do_cancel_job(AkvisJobManager& manager, const std::string& job_id, httplib::Response& res);

enum class AkvisAddJobResult {
    Ok,
    QueueFull,
    DuplicateId,
};

// Enqueues a job; on rejection job_out stays null and the result says why.
AkvisAddJobResult akvis_add_job(AkvisServerRuntime& runtime,
                                AkvisImageGenRequest&& request,
                                std::shared_ptr<AkvisJob>& job_out);

// Single worker thread: parses each request body, switches workloads and runs generation.
void async_job_worker(AkvisServerRuntime& runtime);

// Shared handler for POST /akvis/v1/img_gen and POST /sdcpp/v1/img_gen (routes_akvis.cpp).
// poll_url is the prefix of the job polling endpoint reported in the 202 response.
bool handle_img_gen_request(AkvisServerRuntime& runtime,
                            const httplib::Request& req,
                            httplib::Response& res,
                            const std::string& poll_url = "/akvis/v1/status/");