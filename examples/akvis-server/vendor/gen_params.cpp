// Local copy of the examples/common generation-params JSON request parser,
// trimmed to image generation only (no audio/video keys) and renamed with the
// Akvis prefix. Kept self-contained so akvis-server does not depend on
// examples/common.
#include "gen_params.h"

#include <cctype>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <json.hpp>

#include "log.h"
#include "media_io.h"

using json = nlohmann::json;

namespace {

template <typename T>
struct InputType {
    using type = T;
};
template <typename T>
struct InputType<std::optional<T>> {
    using type = T;
};

template <typename Field>
void load_json_input(const json& object, const char* key, Field& out) {
    if (!object.contains(key))
        return;
    const auto& value = object.at(key);
    if (value.is_null()) {
        out = Field{};
        return;
    }
    using T    = typename InputType<Field>::type;
    bool valid = false;
    if constexpr (std::is_same_v<T, std::string>)
        valid = value.is_string();
    else if constexpr (std::is_same_v<T, bool>)
        valid = value.is_boolean();
    else if constexpr (std::is_integral_v<T>) {
        valid = value.is_number_integer();
        if (valid) {
            if (value.is_number_unsigned())
                valid = value.get<uint64_t>() <= static_cast<uint64_t>(std::numeric_limits<T>::max());
            else {
                const auto integer = value.get<int64_t>();
                valid              = integer >= std::numeric_limits<T>::min() && integer <= std::numeric_limits<T>::max();
            }
        }
    } else if constexpr (std::is_floating_point_v<T>)
        valid = value.is_number();
    else
        valid = value.is_array();
    if (!valid)
        throw std::invalid_argument(std::string(key) + ": invalid value type or range");
    out = value.get<T>();
}

const std::string k_base64_chars =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789+/";

bool is_base64(unsigned char c) {
    return std::isalnum(c) || c == '+' || c == '/';
}

std::vector<uint8_t> decode_base64_bytes(const std::string& encoded_string) {
    int in_len = static_cast<int>(encoded_string.size());
    int i      = 0;
    int j      = 0;
    int in_    = 0;
    uint8_t char_array_4[4];
    uint8_t char_array_3[3];
    std::vector<uint8_t> ret;

    while (in_len-- && encoded_string[in_] != '=' && is_base64(encoded_string[in_])) {
        char_array_4[i++] = encoded_string[in_];
        in_++;
        if (i == 4) {
            for (i = 0; i < 4; i++) {
                char_array_4[i] = static_cast<uint8_t>(k_base64_chars.find(char_array_4[i]));
            }

            char_array_3[0] = (char_array_4[0] << 2) + ((char_array_4[1] & 0x30) >> 4);
            char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
            char_array_3[2] = ((char_array_4[2] & 0x3) << 6) + char_array_4[3];

            for (i = 0; i < 3; i++) {
                ret.push_back(char_array_3[i]);
            }
            i = 0;
        }
    }

    if (i) {
        for (j = i; j < 4; j++) {
            char_array_4[j] = 0;
        }

        for (j = 0; j < 4; j++) {
            char_array_4[j] = static_cast<uint8_t>(k_base64_chars.find(char_array_4[j]));
        }

        char_array_3[0] = (char_array_4[0] << 2) + ((char_array_4[1] & 0x30) >> 4);
        char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
        char_array_3[2] = ((char_array_4[2] & 0x3) << 6) + char_array_4[3];

        for (j = 0; j < i - 1; j++) {
            ret.push_back(char_array_3[j]);
        }
    }

    return ret;
}

bool decode_base64_image(const std::string& encoded_input,
                         int target_channels,
                         int expected_width,
                         int expected_height,
                         AkvisImageOwner& out_image) {
    std::string encoded = encoded_input;
    auto comma_pos      = encoded.find(',');
    if (comma_pos != std::string::npos) {
        encoded = encoded.substr(comma_pos + 1);
    }

    std::vector<uint8_t> image_bytes = decode_base64_bytes(encoded);
    if (image_bytes.empty()) {
        return false;
    }

    int decoded_width    = 0;
    int decoded_height   = 0;
    int resolved_channel = target_channels;
    uint8_t* raw_data    = load_image_from_memory(reinterpret_cast<const char*>(image_bytes.data()),
                                                  static_cast<int>(image_bytes.size()),
                                                  decoded_width,
                                                  decoded_height,
                                                  resolved_channel,
                                                  expected_width,
                                                  expected_height,
                                                  target_channels);
    if (raw_data == nullptr) {
        return false;
    }

    out_image.reset({(uint32_t)decoded_width, (uint32_t)decoded_height, (uint32_t)resolved_channel, raw_data});
    return true;
}

bool parse_image_json_field(const json& parent,
                            const char* key,
                            int channels,
                            AkvisImageOwner& out_image) {
    if (!parent.contains(key)) {
        return true;
    }
    if (parent.at(key).is_null()) {
        out_image.reset({0, 0, (uint32_t)channels, nullptr});
        return true;
    }
    if (!parent.at(key).is_string()) {
        return false;
    }
    return decode_base64_image(parent.at(key).get<std::string>(), channels, 0, 0, out_image);
}

/** Parses a JSON array of base64 image strings into owned images. */
bool parse_image_array_json_field(const json& parent,
                                  const char* key,
                                  int channels,
                                  std::vector<AkvisImageOwner>& out_images) {
    if (!parent.contains(key)) {
        return true;
    }
    if (parent.at(key).is_null()) {
        out_images.clear();
        return true;
    }
    if (!parent.at(key).is_array()) {
        return false;
    }

    out_images.clear();
    for (const auto& item : parent.at(key)) {
        if (!item.is_string()) {
            return false;
        }
        AkvisImageOwner image;
        if (!decode_base64_image(item.get<std::string>(), channels, 0, 0, image)) {
            return false;
        }
        out_images.push_back(std::move(image));
    }
    return true;
}

bool parse_lora_json_field(const json& parent,
                           const std::function<std::string(const std::string&)>& lora_path_resolver,
                           std::map<std::string, float>& lora_map,
                           std::map<std::string, float>& high_noise_lora_map) {
    if (!parent.contains("lora")) {
        return true;
    }
    if (!parent.at("lora").is_array()) {
        return false;
    }

    lora_map.clear();
    high_noise_lora_map.clear();
    for (const auto& item : parent.at("lora")) {
        if (!item.is_object()) {
            return false;
        }

        std::string path = item.value("path", "");
        if (path.empty()) {
            return false;
        }

        std::string resolved_path = lora_path_resolver ? lora_path_resolver(path) : path;
        if (resolved_path.empty()) {
            return false;
        }

        const float multiplier   = item.value("multiplier", 1.0f);
        const bool is_high_noise = item.value("is_high_noise", false);
        if (is_high_noise) {
            high_noise_lora_map[resolved_path] += multiplier;
        } else {
            lora_map[resolved_path] += multiplier;
        }
    }

    return true;
}

}  // namespace

AkvisGenerationParams::AkvisGenerationParams() {
}

bool AkvisGenerationParams::parse_prompt_images_json(const std::string& json_str) {
    auto images = json::parse(json_str, nullptr, false);
    if (!images.is_object()) {
        return false;
    }
    std::map<std::string, AkvisImageOwner> decoded;
    for (auto it = images.begin(); it != images.end(); ++it) {
        if (it.key().empty() || it.key().find('>') != std::string::npos || !it.value().is_string()) {
            return false;
        }
        AkvisImageOwner image;
        if (!decode_base64_image(it.value().get<std::string>(), 3, 0, 0, image)) {
            return false;
        }
        decoded.emplace(it.key(), std::move(image));
    }
    prompt_images = std::move(decoded);
    return true;
}

/** Populates generation params from a JSON payload (server APIs); returns false on any malformed field. */
bool AkvisGenerationParams::from_json_str(
    const std::string& json_str,
    const std::function<std::string(const std::string&)>& lora_path_resolver) try {
    json j;
    try {
        j = json::parse(json_str);
    } catch (...) {
        LOG_ERROR("json parse failed %s", json_str.c_str());
        return false;
    }

    if (j.contains("image_preprocess"))
        throw std::invalid_argument("image_preprocess requires a DGL script");
    if (j.contains("prompt_images") && !parse_prompt_images_json(j["prompt_images"].dump()))
        return false;

    if ((j.contains("ref_image_args") && j["ref_image_args"] != "") ||
        (j.contains("increase_ref_index") && j["increase_ref_index"] != false))
        throw std::invalid_argument("reference overrides require a DGL script");
    auto load_if_exists = [&](const char* key, auto& out) { load_json_input(j, key, out); };

    load_if_exists("prompt", prompt);
    load_if_exists("negative_prompt", negative_prompt);
    load_if_exists("ad_model", ad_model_path);
    load_if_exists("ad_prompt", ad_prompt);
    load_if_exists("ad_negative_prompt", ad_negative_prompt);
    load_if_exists("extra_ad_args", extra_ad_args);
    load_if_exists("cache_mode", cache_mode);
    load_if_exists("cache_option", cache_option);
    load_if_exists("scm_mask", scm_mask);

    load_if_exists("clip_skip", clip_skip);
    load_if_exists("width", width);
    load_if_exists("height", height);
    load_if_exists("batch_count", batch_count);
    load_if_exists("qwen_image_layers", qwen_image_layers);
    load_if_exists("upscale_repeats", upscale_repeats);
    load_if_exists("seed", seed);

    load_if_exists("strength", strength);
    load_if_exists("control_strength", control_strength);
    load_if_exists("control_type", control_type);
    load_if_exists("ip_adapter_strength", ip_adapter_strength);
    load_if_exists("moe_boundary", moe_boundary);

    load_if_exists("embed_image_metadata", embed_image_metadata);

    if (j.contains("hires") && j["hires"].is_object()) {
        const json& hires_json = j["hires"];
        load_json_input(hires_json, "enabled", hires_enabled);
        load_json_input(hires_json, "upscaler", hires_upscaler);
        load_json_input(hires_json, "scale", hires_scale);
        load_json_input(hires_json, "target_width", hires_width);
        load_json_input(hires_json, "target_height", hires_height);
        load_json_input(hires_json, "steps", hires_steps);
        load_json_input(hires_json, "denoising_strength", hires_denoising_strength);
        load_json_input(hires_json, "custom_sigmas", hires_custom_sigmas);
        load_json_input(hires_json, "upscale_tile_size", hires_upscale_tile_size);
    }

    auto parse_sample_params_json = [&](const json& sample_json,
                                        AkvisSampleParams& target_params,
                                        std::string& target_extra_sample_args,
                                        std::optional<std::vector<int>>& target_skip_layers,
                                        std::optional<std::vector<float>>* target_custom_sigmas) {
        load_json_input(sample_json, "sample_steps", target_params.sample_steps);
        load_json_input(sample_json, "eta", target_params.eta);
        load_json_input(sample_json, "shifted_timestep", target_params.shifted_timestep);
        load_json_input(sample_json, "flow_shift", target_params.flow_shift);
        load_json_input(sample_json, "extra_sample_args", target_extra_sample_args);
        if (target_custom_sigmas)
            load_json_input(sample_json, "custom_sigmas", *target_custom_sigmas);
        load_json_input(sample_json, "sample_method", target_params.sample_method);
        load_json_input(sample_json, "scheduler", target_params.scheduler);
        if (sample_json.contains("guidance") && sample_json["guidance"].is_object()) {
            const json& guidance_json = sample_json["guidance"];
            load_json_input(guidance_json, "txt_cfg", target_params.guidance.txt_cfg);
            load_json_input(guidance_json, "img_cfg", target_params.guidance.img_cfg);
            load_json_input(guidance_json, "distilled_guidance", target_params.guidance.distilled_guidance);
            if (guidance_json.contains("slg") && guidance_json["slg"].is_object()) {
                const json& slg_json = guidance_json["slg"];
                load_json_input(slg_json, "layers", target_skip_layers);
                load_json_input(slg_json, "layer_start", target_params.guidance.slg.layer_start);
                load_json_input(slg_json, "layer_end", target_params.guidance.slg.layer_end);
                load_json_input(slg_json, "scale", target_params.guidance.slg.scale);
            }
        }
    };

    if (j.contains("sample_params") && j["sample_params"].is_object()) {
        parse_sample_params_json(j["sample_params"], sample_params, extra_sample_args, skip_layers, &custom_sigmas);
    }
    if (j.contains("high_noise_sample_params") && j["high_noise_sample_params"].is_object()) {
        parse_sample_params_json(j["high_noise_sample_params"],
                                 high_noise_sample_params,
                                 high_noise_extra_sample_args,
                                 high_noise_skip_layers,
                                 nullptr);
    }

    if (j.contains("vae_tiling_params") && j["vae_tiling_params"].is_object()) {
        const json& tiling_json = j["vae_tiling_params"];
        load_json_input(tiling_json, "enabled", vae_tiling_params.enabled);
        load_json_input(tiling_json, "temporal_tiling", vae_tiling_params.temporal_tiling);
        load_json_input(tiling_json, "tile_size_w", vae_tiling_params.tile_size_w);
        load_json_input(tiling_json, "tile_size_h", vae_tiling_params.tile_size_h);
        load_json_input(tiling_json, "target_overlap", vae_tiling_params.target_overlap);
        load_json_input(tiling_json, "rel_size_w", vae_tiling_params.rel_size_w);
        load_json_input(tiling_json, "rel_size_h", vae_tiling_params.rel_size_h);
        load_json_input(tiling_json, "extra_tiling_args", extra_tiling_args);
    }

    if (!parse_lora_json_field(j, lora_path_resolver, lora_map, high_noise_lora_map)) {
        LOG_ERROR("invalid lora");
        return false;
    }
    auto load_image = [&](const char* key, int channels, AkvisImageOwner& image) {
        if (!parse_image_json_field(j, key, channels, image)) {
            LOG_ERROR("invalid %s", key);
            return false;
        }
        return true;
    };
    if (!load_image("init_image", 0, init_image) ||
        !load_image("end_image", 3, end_image) ||
        !load_image("mask_image", 1, mask_image) ||
        !load_image("control_image", 3, control_image) ||
        !load_image("ip_adapter_image", 3, ip_adapter_image)) {
        return false;
    }
    if (!parse_image_array_json_field(j, "ref_images", 0, ref_images)) {
        LOG_ERROR("invalid input image array");
        return false;
    }

    return true;
} catch (const std::exception& error) {
    LOG_ERROR("invalid generation parameters: %s", error.what());
    return false;
}