#include "media_metadata.h"

#include <cstring>
#include <limits>

// The upstream public chunk-builder API (sd_get_metadata_chunk / SD_METADATA_*) was removed
// after this file was vendored, so the container chunks are built here directly. The logic
// mirrors the old sd::metadata helpers: JPEG COM segments and PNG iTXt chunks carry the
// generation text; an empty text is a no-op that succeeds.

namespace {

std::string xml_text(const std::string& info) {
    std::string escaped;
    for (char c : info) {
        switch (c) {
            case '&':
                escaped += "&amp;";
                break;
            case '<':
                escaped += "&lt;";
                break;
            case '>':
                escaped += "&gt;";
                break;
            case '"':
                escaped += "&quot;";
                break;
            case '\'':
                escaped += "&apos;";
                break;
            default:
                escaped += c;
                break;
        }
    }
    return escaped;
}

// COM segment: 0xFF 0xFE, big-endian length covering the two length bytes, then the payload.
bool jpeg_comment(std::vector<uint8_t>& comments, const std::string& label, const std::string& value) {
    if (value.empty())
        return true;
    const size_t size = label.size() + 1 + value.size() + 1;
    if (size > 0xffff - 2)  // the uint16 length field covers itself
        return false;
    const size_t length = size + 2;
    std::vector<uint8_t> segment{0xff, 0xfe, uint8_t(length >> 8), uint8_t(length)};
    segment.insert(segment.end(), label.begin(), label.end());
    segment.push_back(0);
    segment.insert(segment.end(), value.begin(), value.end());
    segment.push_back(0);
    comments.insert(comments.end(), segment.begin(), segment.end());
    return true;
}

void append_u32(std::vector<uint8_t>& bytes, uint32_t value) {
    for (int i = 3; i >= 0; --i)
        bytes.push_back(uint8_t(value >> (8 * i)));
}

bool png_text(std::vector<uint8_t>& chunks, const std::string& label, const std::string& value) {
    if (value.empty())
        return true;
    const size_t size = label.size() + 5 + value.size();
    if (size > std::numeric_limits<uint32_t>::max())
        return false;
    append_u32(chunks, uint32_t(size));
    const size_t start = chunks.size();
    chunks.insert(chunks.end(), {'i', 'T', 'X', 't'});
    chunks.insert(chunks.end(), label.begin(), label.end());
    // compression flag, compression method, language tag and translated keyword: all empty
    chunks.insert(chunks.end(), 5, 0);
    chunks.insert(chunks.end(), value.begin(), value.end());
    uint32_t crc = 0xffffffff;
    for (size_t i = start; i < chunks.size(); ++i) {
        crc ^= chunks[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1)));
    }
    append_u32(chunks, ~crc);
    return true;
}

}  // namespace

std::string generation_xmp(const std::string& parameters) {
    if (parameters.empty())
        return "";
    return "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">"
           "<rdf:Description rdf:about=\"\" xmlns:sdcpp=\"https://github.com/leejet/stable-diffusion.cpp/ns/1.0/\">"
           "<sdcpp:parameters>" +
           xml_text(parameters) + "</sdcpp:parameters></rdf:Description></rdf:RDF></x:xmpmeta>";
}

bool embed_jpeg_metadata(std::vector<uint8_t>& image, const std::string& parameters) {
    if (parameters.empty())
        return true;
    std::vector<uint8_t> comments;
    if (image.size() < 2 || !jpeg_comment(comments, "parameters", parameters))
        return false;
    image.insert(image.begin() + 2, comments.begin(), comments.end());
    return true;
}

bool embed_png_metadata(std::vector<uint8_t>& image, const std::string& source) {
    if (source.empty())
        return true;
    if (image.size() < 33 || std::memcmp(image.data() + 12, "IHDR", 4))
        return false;
    std::vector<uint8_t> chunks;
    if (!png_text(chunks, "parameters", source))
        return false;
    image.insert(image.begin() + 33, chunks.begin(), chunks.end());
    return true;
}