#pragma once

#include <string>

#include "httplib.h"
#include "runtime.h"

void register_index_endpoints(httplib::Server& svr, const AkvisServerParams& server_params, const std::string& index_html);
void register_akvis_api_endpoints(httplib::Server& svr, AkvisServerRuntime& runtime);
void register_sdcpp_api_endpoints(httplib::Server& svr, AkvisServerRuntime& runtime);