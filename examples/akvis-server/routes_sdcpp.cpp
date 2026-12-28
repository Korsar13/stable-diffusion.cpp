#include "routes.h"

#include <mutex>
#include <string>

#include "async_jobs.h"
#include "my_server.h"
#include "vendor/log.h"

// The sdcpp API shares the akvis img_gen pipeline; only the polling/cancel URLs differ.
void register_sdcpp_api_endpoints(httplib::Server& svr, AkvisServerRuntime& runtime) {
    AkvisServerRuntime* rt = &runtime;

    svr.Post("/sdcpp/v1/img_gen", [rt](const httplib::Request& req, httplib::Response& res) {
        handle_img_gen_request(*rt, req, res, "/sdcpp/v1/jobs/");
    });

    svr.Get(R"(/sdcpp/v1/jobs/([A-Za-z0-9_\.\-]+))", [rt](const httplib::Request& req, httplib::Response& res) {
        AkvisJobManager& manager = *rt->job_mgr;
        std::lock_guard<std::mutex> lock(manager.mtx);
        purge_expired_jobs(manager);

        std::string job_id = req.matches[1];
        auto it            = manager.jobs.find(job_id);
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
    });

    svr.Post(R"(/sdcpp/v1/jobs/([A-Za-z0-9_\.\-]+)/cancel)", [rt](const httplib::Request& req, httplib::Response& res) {
        std::string job_id = req.matches[1];
        do_cancel_job(*rt->job_mgr, job_id, res);
    });
}