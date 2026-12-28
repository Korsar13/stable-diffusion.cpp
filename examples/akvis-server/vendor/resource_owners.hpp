// Local copy of examples/common/resource_owners.hpp, trimmed to image generation
// only (no audio/video, no sd_opt/sd_ctx/upscaler helpers) and renamed with the
// Akvis prefix so akvis-server does not duplicate upstream example names.
#ifndef __AKVIS_VENDOR_RESOURCE_OWNERS_H__
#define __AKVIS_VENDOR_RESOURCE_OWNERS_H__

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "stable-diffusion.h"

struct AkvisImage {
    uint32_t width;
    uint32_t height;
    uint32_t channel;
    uint8_t* data;
    sd_tensor_t* storage = nullptr;
};

struct AkvisTensorDeleter {
    void operator()(sd_tensor_t* tensor) const { sd_tensor_free(tensor); }
};
using AkvisTensorPtr = std::unique_ptr<sd_tensor_t, AkvisTensorDeleter>;

static inline AkvisImage akvis_tensor_image_view(const sd_tensor_t* tensor) {
    if (!tensor)
        return {};
    return {uint32_t(sd_tensor_dim(tensor, 1)), uint32_t(sd_tensor_dim(tensor, 2)), uint32_t(sd_tensor_dim(tensor, 0)),
            const_cast<uint8_t*>(static_cast<const uint8_t*>(sd_tensor_data(tensor)))};
}

static inline void akvis_image_free(AkvisImage* image) {
    if (!image)
        return;
    if (image->storage)
        sd_tensor_free(image->storage);
    else
        free(image->data);
    *image = {};
}

static inline AkvisTensorPtr akvis_image_tensor(const AkvisImage& image) {
    if (!image.data)
        return {};
    if (image.storage && sd_tensor_data(image.storage) == image.data &&
        sd_tensor_dim(image.storage, 0) == image.channel && sd_tensor_dim(image.storage, 1) == image.width && sd_tensor_dim(image.storage, 2) == image.height)
        return AkvisTensorPtr(sd_tensor_retain(image.storage));
    const int64_t shape[] = {image.channel, image.width, image.height};
    return AkvisTensorPtr(sd_tensor_create(SD_TENSOR_U8, 3, shape, image.data, size_t(image.width) * image.height * image.channel));
}

struct FreeDeleter {
    void operator()(void* ptr) const {
        free(ptr);
    }
};

template <typename T>
using FreeUniquePtr = std::unique_ptr<T, FreeDeleter>;

class AkvisImageOwner {
private:
    static AkvisImage copy_image(const AkvisImage& image) {
        if (image.data == nullptr) {
            return {image.width, image.height, image.channel, nullptr};
        }

        const size_t byte_count = static_cast<size_t>(image.width) * image.height * image.channel;
        uint8_t* raw_copy       = static_cast<uint8_t*>(malloc(byte_count));
        if (raw_copy == nullptr) {
            return {0, 0, 0, nullptr};
        }

        std::memcpy(raw_copy, image.data, byte_count);
        return {image.width, image.height, image.channel, raw_copy};
    }

    AkvisImage image_ = {0, 0, 0, nullptr};
    AkvisTensorPtr public_tensor_;

public:
    AkvisImageOwner() = default;
    explicit AkvisImageOwner(AkvisImage image)
        : image_(image) {
    }

    AkvisImageOwner(const AkvisImageOwner& other)
        : image_(copy_image(other.image_)) {
    }

    AkvisImageOwner& operator=(const AkvisImageOwner& other) {
        if (this != &other) {
            reset(copy_image(other.image_));
        }
        return *this;
    }

    AkvisImageOwner(AkvisImageOwner&& other) noexcept
        : image_(other.release()) {
    }

    AkvisImageOwner& operator=(AkvisImageOwner&& other) noexcept {
        if (this != &other) {
            reset();
            image_ = other.release();
        }
        return *this;
    }

    ~AkvisImageOwner() {
        reset();
    }

    const sd_tensor_t* tensor() {
        public_tensor_ = akvis_image_tensor(image_);
        return public_tensor_.get();
    }

    AkvisImage* put() {
        if (image_.data != nullptr) {
            akvis_image_free(&image_);
            image_.data = nullptr;
        }
        image_.width   = 0;
        image_.height  = 0;
        image_.channel = 0;
        return &image_;
    }

    AkvisImage& get() {
        return image_;
    }

    const AkvisImage& get() const {
        return image_;
    }

    AkvisImage release() {
        AkvisImage image = image_;
        image_           = {0, 0, 0, nullptr};
        return image;
    }

    void reset(AkvisImage image = {0, 0, 0, nullptr}) {
        if (image_.data != nullptr) {
            akvis_image_free(&image_);
        }
        image_ = image;
    }
};

#endif  // __AKVIS_VENDOR_RESOURCE_OWNERS_H__