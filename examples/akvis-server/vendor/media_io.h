// Local copy of examples/common/media_io.h, trimmed to image generation only
// (no audio/video, no webp/webm). Kept self-contained so akvis-server does not
// depend on examples/common.
#ifndef __AKVIS_VENDOR_MEDIA_IO_H__
#define __AKVIS_VENDOR_MEDIA_IO_H__

#include <cstdint>
#include <string>
#include <vector>

enum class EncodedImageFormat {
    JPEG,
    PNG,
    WEBP,
    UNKNOWN,
};

std::vector<uint8_t> encode_image_to_vector(EncodedImageFormat format,
                                            const uint8_t* image,
                                            int width,
                                            int height,
                                            int channels,
                                            const std::string& parameters = "",
                                            int quality                   = 90);

uint8_t* load_image_from_memory(const char* image_bytes,
                                int len,
                                int& width,
                                int& height,
                                int& out_channel,
                                int expected_width   = 0,
                                int expected_height  = 0,
                                int expected_channel = 3);

#endif  // __AKVIS_VENDOR_MEDIA_IO_H__