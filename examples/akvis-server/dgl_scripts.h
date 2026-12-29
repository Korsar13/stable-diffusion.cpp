#ifndef AKVIS_DGL_SCRIPTS_H
#define AKVIS_DGL_SCRIPTS_H

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "json.hpp"

// DGL parses string and scalar literals as JSON (parser.cpp scalar_literal), so every
// interpolated value must be emitted as a JSON literal. This escapes prompts, model
// paths and other request text safely.
inline std::string dgl_literal(const nlohmann::json& value) {
    return value.dump();
}

inline std::string dgl_str(const std::string& value) {
    return nlohmann::json(value).dump();
}

struct AkvisDglParams {
    // Model paths, absolute UTF-8. Empty entries are the caller's error, not a generator case.
    std::string checkpoint;      // workload "model": SDXL/SD1.5 checkpoint
    std::string vae_path;        // resolved VAE path (checkpoint when the workload has no "vae")
    std::string diffusion_model; // workload "diffusion-model"
    std::string llm;             // workload "llm": text encoder for DiT routes
    std::string clip_vision;     // workload "clip_vision"
    std::string ip_adapter;      // workload "ip-adapter"
    std::string control_net;     // workload "control-net", optional
    std::string family;          // optional workload "family"; empty lets loaders auto-detect

    std::string prompt;
    std::string negative_prompt;
    bool zero_negative = true;
    int64_t seed         = 1;
    int     width        = 1024;
    int     height       = 1024;
    int     steps        = 20;
    double  cfg_scale    = 1.0;
    std::string method    = "euler";
    std::string scheduler = "discrete";
    std::string rng_type  = "cpu";

    // VAE tiling is always on (AKVIS requirement); zero tile sizes mean auto-computed.
    int    tile_size_w    = 0;
    int    tile_size_h    = 0;
    double target_overlap = 0.125;

    double ip_adapter_strength = 1.0;
    double control_strength    = 1.0;

    std::vector<std::pair<std::string, double>> loras;

    bool offload_to_cpu = true;
};

namespace akvis_dgl {

// Named arguments shared by every load_* builtin and ip_adapter::load/controlnet::load.
// with_family = false matches the ip-adapter reference scripts, which load the vision
// encoder without an explicit family.
inline std::string loader_args(const AkvisDglParams& p, bool with_family = true) {
    std::string args;
    if (with_family && !p.family.empty()) {
        args += ", family = " + dgl_str(p.family);
    }
    if (p.offload_to_cpu) {
        args += ", params_backend = \"cpu\"";
    }
    return args;
}

// VAE tiling is always forced on; the request cannot disable it. Zero tile sizes mean
// auto-computed tile sizes (the built-in default), matching the old akvis behavior.
inline std::string vae_tiling_arg(const AkvisDglParams& p) {
    std::string args;
    if (p.tile_size_w > 0) {
        args += "tile_size_w = " + dgl_literal(p.tile_size_w) + ", ";
    }
    if (p.tile_size_h > 0) {
        args += "tile_size_h = " + dgl_literal(p.tile_size_h) + ", ";
    }
    args += "target_overlap = " + dgl_literal(p.target_overlap);
    return ", tiling = tiling(" + args + ")";
}

inline std::string lora_lines(const AkvisDglParams& p, const std::string& model_var) {
    std::string out;
    for (size_t i = 0; i < p.loras.size(); ++i) {
        out += "    lora" + std::to_string(i) + " = load_lora(" + dgl_str(p.loras[i].first) + ")\n";
        out += "    " + model_var + " = apply_lora(" + model_var + ", lora" + std::to_string(i) +
               ", weight = " + dgl_literal(p.loras[i].second) + ")\n";
    }
    return out;
}

// docs/dgl/sd/sdxl-txt2img.dgl: SDXL negative-prompt zeroing for empty negative prompts.
inline const char* sdxl_zero_text_fn() {
    return R"(fn sdxl_zero_text(cond) {
    zeroed = zero_out(cond, fields = ["crossattn"])
    pooled_zeros = tensor::zeros_like(cond.vector[:1280])
    adm = tensor::replace_slice(cond.vector, pooled_zeros, axis = 0, start = 0)
    return {crossattn = zeroed.crossattn, vector = adm}
}

)";
}

// docs/dgl/ip_adapter/ip-adapter-sdxl-controlnet.dgl: center-crop and resize a control hint.
inline const char* fit_canvas_fn() {
    return R"(fn fit_canvas(input, width, height, mode) {
    shape = tensor::shape(input)
    crop_width = math::min(shape[1], math::floor(shape[2] * width / height))
    crop_height = math::min(shape[2], math::floor(shape[1] * height / width))
    start = [math::floor((shape[1] - crop_width) / 2), math::floor((shape[2] - crop_height) / 2)]
    cropped = tensor::crop(input, axes = [1, 2], start = start, size = [crop_width, crop_height])
    return tensor::interpolate(cropped, size = [width, height], axes = [1, 2], mode = mode)
}

)";
}

// DiT text-to-image without CFG (docs/dgl/z_image/z-image-turbo-txt2img.dgl).
inline std::string make_dit_script(const AkvisDglParams& p) {
    std::string s = "# version: 0.0.0\n\nvar {\n";
    s += "    dit_path  = " + dgl_str(p.diffusion_model) + "\n";
    s += "    text_path = " + dgl_str(p.llm) + "\n";
    s += "    vae_path  = " + dgl_str(p.vae_path) + "\n";
    s += "    prompt = " + dgl_str(p.prompt) + "\n";
    s += "    seed = " + dgl_literal(p.seed) + "\n";
    s += "    rng_type = " + dgl_str(p.rng_type) + "\n";
    s += "    width = " + dgl_literal(p.width) + "\n";
    s += "    height = " + dgl_literal(p.height) + "\n";
    s += "    steps = " + dgl_literal(p.steps) + "\n";
    s += "    method = " + dgl_str(p.method) + "\n";
    s += "    scheduler = " + dgl_str(p.scheduler) + "\n";
    s += "}\n\nfn main() {\n";
    s += "    model = load_dit(dit_path" + loader_args(p) + ")\n";
    s += "    text = load_text_encoder(text_path" + loader_args(p) + ")\n";
    s += "    vae = load_vae(vae_path" + loader_args(p) + ")\n";
    s += lora_lines(p, "model");
    s += R"(    base = tensor::zeros(latent_shape(vae, width = width, height = height))
    condition = encode_prompt(text, prompt, width = width, height = height)
    predict = predictor(model, condition)
    sigmas = make_sigmas(predict, latent = base, steps = steps, scheduler = scheduler)
    rng = make_rng(rng_type, seed = seed)
    start = add_noise(predict, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = predict, method = method, rng = rng)
    image = vae_decode(vae, dit_to_vae_latents(vae, latent))" +
          vae_tiling_arg(p) + ")" + R"(
    return {image = image}
}
)";
    return s;
}

// SDXL text-to-image with optional CFG (docs/dgl/sd/sdxl-txt2img.dgl).
inline std::string make_sdxl_script(const AkvisDglParams& p) {
    const bool use_cfg = p.cfg_scale > 1.0;

    std::string s = "# version: 0.0.0\n\nvar {\n";
    s += "    model_path = " + dgl_str(p.checkpoint) + "\n";
    s += "    vae_path = " + dgl_str(p.vae_path) + "\n";
    s += "    prompt = " + dgl_str(p.prompt) + "\n";
    s += "    negative_prompt = " + dgl_str(p.negative_prompt) + "\n";
    s += "    seed = " + dgl_literal(p.seed) + "\n";
    s += "    rng_type = " + dgl_str(p.rng_type) + "\n";
    s += "    width = " + dgl_literal(p.width) + "\n";
    s += "    height = " + dgl_literal(p.height) + "\n";
    s += "    steps = " + dgl_literal(p.steps) + "\n";
    s += "    cfg_scale = " + dgl_literal(p.cfg_scale) + "\n";
    s += "    method = " + dgl_str(p.method) + "\n";
    s += "    scheduler = " + dgl_str(p.scheduler) + "\n";
    s += "}\n\n";

    if (p.zero_negative) {
        s += sdxl_zero_text_fn();
    }

    s += "fn main() {\n";
    s += "    model = load_unet(model_path" + loader_args(p) + ")\n";
    s += "    text = load_text_encoder(model_path" + loader_args(p) + ")\n";
    s += "    vae = load_vae(vae_path, conv_scale = 0.03125" + loader_args(p) + ")\n";
    s += lora_lines(p, "model");
    s += R"(    base = tensor::zeros(latent_shape(vae, width = width, height = height))
    positive = encode_prompt(text, prompt, width = width, height = height))";
    if (use_cfg) {
        s += R"(
    negative_text = encode_prompt(text, negative_prompt, width = width, height = height)
    negative = )";
        s += p.zero_negative ? "sdxl_zero_text(negative_text)"
                             : "{crossattn = negative_text.crossattn, vector = negative_text.vector}";
        s += R"(
    pos = predictor(model, positive)
    neg = predictor(model, negative)
    guided = cfg(pos, neg, scale = cfg_scale))";
    } else {
        s += R"(
    guided = predictor(model, positive))";
    }
    s += R"(
    sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler)
    rng = make_rng(rng_type, seed = seed)
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = rng)
    image = vae_decode(vae, unet_to_vae_latents(vae, latent))" +
          vae_tiling_arg(p) + ")" + R"(
    return {image = image}
}
)";
    return s;
}

// IP-Adapter token projection (docs/dgl/ip_adapter/ip-adapter-sdxl.dgl). The result is
// cached per adapter weights and reference image, so the vision encoder runs only on a
// cache miss. Input: "reference" U8 [C,W,H]. Returns {positive, negative} projected tokens.
inline std::string make_ipa_tokens_script(const AkvisDglParams& p) {
    std::string s = "# version: 0.0.0\n\nvar {\n";
    s += "    vision_encoder_path = " + dgl_str(p.clip_vision) + "\n";
    s += "    ip_adapter_path = " + dgl_str(p.ip_adapter) + "\n";
    s += "}\n\nfn main(reference) {\n";
    s += "    vision = load_vision_encoder(vision_encoder_path" + loader_args(p, false) + ")\n";
    s += "    adapter = ip_adapter::load(ip_adapter_path" + loader_args(p) + ")\n";
    s += R"(    embedding = encode_vision(vision, reference, pooled = true)
    positive = ip_adapter::project(adapter, embedding)
    negative = ip_adapter::project(adapter, tensor::zeros_like(embedding))
    return {positive = positive, negative = negative}
}
)";
    return s;
}

// IP-Adapter main pass. Tokens arrive as tensor inputs so the cached projection skips the
// vision encoder; the adapter itself is still loaded here for ip_adapter::apply. When the
// workload has a control-net, "control_image" is an additional tensor input (U8 [C,W,H]).
inline std::string make_ipa_main_script(const AkvisDglParams& p) {
    const bool use_cfg  = p.cfg_scale > 1.0;
    const bool has_ctrl = !p.control_net.empty();

    std::string s = "# version: 0.0.0\n\nvar {\n";
    s += "    model_path = " + dgl_str(p.checkpoint) + "\n";
    s += "    vae_path = " + dgl_str(p.vae_path) + "\n";
    s += "    ip_adapter_path = " + dgl_str(p.ip_adapter) + "\n";
    if (has_ctrl) {
        s += "    control_path = " + dgl_str(p.control_net) + "\n";
    }
    s += "    prompt = " + dgl_str(p.prompt) + "\n";
    s += "    negative_prompt = " + dgl_str(p.negative_prompt) + "\n";
    s += "    seed = " + dgl_literal(p.seed) + "\n";
    s += "    rng_type = " + dgl_str(p.rng_type) + "\n";
    s += "    width = " + dgl_literal(p.width) + "\n";
    s += "    height = " + dgl_literal(p.height) + "\n";
    s += "    steps = " + dgl_literal(p.steps) + "\n";
    s += "    cfg_scale = " + dgl_literal(p.cfg_scale) + "\n";
    s += "    method = " + dgl_str(p.method) + "\n";
    s += "    scheduler = " + dgl_str(p.scheduler) + "\n";
    s += "    ip_adapter_strength = " + dgl_literal(p.ip_adapter_strength) + "\n";
    if (has_ctrl) {
        s += "    control_strength = " + dgl_literal(p.control_strength) + "\n";
    }
    s += "}\n\n";

    if (p.zero_negative) {
        s += sdxl_zero_text_fn();
    }
    if (has_ctrl) {
        s += fit_canvas_fn();
    }

    s += "fn main(pos_tokens, neg_tokens";
    if (has_ctrl) {
        s += ", control_image";
    }
    s += ") {\n";
    s += "    model = load_unet(model_path" + loader_args(p) + ")\n";
    s += "    text = load_text_encoder(model_path" + loader_args(p) + ")\n";
    s += "    vae = load_vae(vae_path, conv_scale = 0.03125" + loader_args(p) + ")\n";
    s += "    adapter = ip_adapter::load(ip_adapter_path" + loader_args(p) + ")\n";
    s += lora_lines(p, "model");
    s += R"(    positive = ip_adapter::apply(encode_prompt(text, prompt, width = width, height = height), adapter, pos_tokens, strength = ip_adapter_strength)
    negative_text = encode_prompt(text, negative_prompt, width = width, height = height)
    negative_condition = )";
    s += p.zero_negative ? "sdxl_zero_text(negative_text)"
                         : "{crossattn = negative_text.crossattn, vector = negative_text.vector}";
    s += R"(
    negative = ip_adapter::apply(negative_condition, adapter, neg_tokens, strength = ip_adapter_strength))";
    if (has_ctrl) {
        s += R"(
    control = controlnet::load(control_path)" + loader_args(p) + R"(
    hint = fit_canvas(control_image, width, height, mode = "nearest")
    positive = controlnet::apply(positive, control, hint, strength = control_strength)
    negative = controlnet::apply(negative, control, hint, strength = control_strength))";
    }
    if (use_cfg) {
        s += R"(
    pos = predictor(model, positive, prediction = "eps")
    neg = predictor(model, negative, prediction = "eps")
    guided = cfg(pos, neg, scale = cfg_scale))";
    } else {
        s += R"(
    guided = predictor(model, positive, prediction = "eps"))";
    }
    s += R"(
    base = tensor::zeros(latent_shape(vae, width = width, height = height))
    sigmas = make_sigmas(guided, latent = base, scheduler = scheduler, steps = steps)
    rng = make_rng(rng_type, seed = seed)
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = rng)
    image = vae_decode(vae, unet_to_vae_latents(vae, latent))" +
          vae_tiling_arg(p) + ")" + R"(
    return {image = image}
}
)";
    return s;
}

}  // namespace akvis_dgl

#endif  // AKVIS_DGL_SCRIPTS_H