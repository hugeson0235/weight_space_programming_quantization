#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

#ifndef GGML_WSP_LLAMA_COMMIT
#error "GGML_WSP_LLAMA_COMMIT must identify the pinned llama.cpp checkout"
#endif

#if defined(_WIN32)
#define GGML_WSP_API extern "C" __declspec(dllexport)
#else
#define GGML_WSP_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr std::uint32_t kAbiVersion = 1;
constexpr int kByteRoleCode = 1;
constexpr int kByteRoleScale = 2;
thread_local std::string g_last_error;

void set_error(const std::string & message) {
    g_last_error = message;
}

bool valid_type_id(std::int32_t raw_type) {
    return raw_type >= 0 && raw_type < static_cast<std::int32_t>(GGML_TYPE_COUNT);
}

bool supported_type(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

const ggml_type_traits * checked_traits(std::int32_t raw_type) {
    if (!valid_type_id(raw_type)) {
        set_error("ggml type id is outside GGML_TYPE_COUNT");
        return nullptr;
    }
    const auto type = static_cast<enum ggml_type>(raw_type);
    if (!supported_type(type)) {
        set_error("ggml type is outside the WSP quantization allowlist");
        return nullptr;
    }
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    if (traits == nullptr || traits->to_float == nullptr || traits->from_float_ref == nullptr) {
        set_error("ggml type lacks deterministic reference quantization traits");
        return nullptr;
    }
    if (traits->blck_size <= 0 || traits->type_size == 0) {
        set_error("ggml type reported invalid block dimensions");
        return nullptr;
    }
    return traits;
}

bool equal_ignoring_ascii_case(const char * left, const char * right) {
    if (left == nullptr || right == nullptr) {
        return false;
    }
    while (*left != '\0' && *right != '\0') {
        const auto lhs = static_cast<unsigned char>(*left++);
        const auto rhs = static_cast<unsigned char>(*right++);
        if (std::tolower(lhs) != std::tolower(rhs)) {
            return false;
        }
    }
    return *left == '\0' && *right == '\0';
}

bool checked_region_sizes(
    const ggml_type_traits * traits,
    std::size_t block_count,
    std::size_t source_size,
    std::size_t destination_count
) {
    if (block_count == 0) {
        set_error("block_count must be positive");
        return false;
    }
    const auto blocks = static_cast<std::size_t>(traits->blck_size);
    const auto bytes = traits->type_size;
    if (blocks == 0 || bytes == 0) {
        set_error("ggml traits reported a zero block or type size");
        return false;
    }
    if (block_count > std::numeric_limits<std::size_t>::max() / bytes ||
        block_count > std::numeric_limits<std::size_t>::max() / blocks) {
        set_error("block region size overflow");
        return false;
    }
    if (source_size != block_count * bytes || destination_count != block_count * blocks) {
        set_error("source/destination size does not match whole quant blocks");
        return false;
    }
    if (destination_count > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
        set_error("logical element count exceeds ggml trait interface");
        return false;
    }
    return true;
}

bool byte_inside(std::size_t index, std::size_t start, std::size_t length) {
    return index >= start && index < start + length;
}

template <typename Block, typename Member>
bool byte_inside_member(std::size_t index, std::size_t offset, Member Block::* member) {
    const auto * block = static_cast<const Block *>(nullptr);
    return byte_inside(index, offset, sizeof(block->*member));
}

int block_byte_role(enum ggml_type type, std::size_t index) {
    const std::size_t type_size = ggml_type_size(type);
    if (index >= type_size) {
        return 0;
    }
    bool code = false;
    switch (type) {
        case GGML_TYPE_Q2_K:
            code = byte_inside_member(index, offsetof(block_q2_K, qs), &block_q2_K::qs);
            break;
        case GGML_TYPE_Q3_K:
            code = byte_inside_member(index, offsetof(block_q3_K, hmask), &block_q3_K::hmask) ||
                   byte_inside_member(index, offsetof(block_q3_K, qs), &block_q3_K::qs);
            break;
        case GGML_TYPE_Q4_K:
            code = byte_inside_member(index, offsetof(block_q4_K, qs), &block_q4_K::qs);
            break;
        case GGML_TYPE_Q5_K:
            code = byte_inside_member(index, offsetof(block_q5_K, qh), &block_q5_K::qh) ||
                   byte_inside_member(index, offsetof(block_q5_K, qs), &block_q5_K::qs);
            break;
        case GGML_TYPE_Q6_K:
            code = byte_inside_member(index, offsetof(block_q6_K, ql), &block_q6_K::ql) ||
                   byte_inside_member(index, offsetof(block_q6_K, qh), &block_q6_K::qh);
            break;
        case GGML_TYPE_Q8_0:
            code = byte_inside_member(index, offsetof(block_q8_0, qs), &block_q8_0::qs);
            break;
        default:
            return 0;
    }
    return code ? kByteRoleCode : kByteRoleScale;
}

}  // namespace

GGML_WSP_API std::uint32_t ggml_wsp_bridge_abi_version() {
    return kAbiVersion;
}

GGML_WSP_API const char * ggml_wsp_llama_commit() {
    return GGML_WSP_LLAMA_COMMIT;
}

GGML_WSP_API const char * ggml_wsp_last_error() {
    return g_last_error.c_str();
}

GGML_WSP_API int ggml_wsp_type_from_name(const char * name, std::int32_t * out_type) {
    g_last_error.clear();
    if (name == nullptr || out_type == nullptr) {
        set_error("type name and output pointer are required");
        return -1;
    }
    for (std::int32_t raw = 0; raw < static_cast<std::int32_t>(GGML_TYPE_COUNT); ++raw) {
        const auto type = static_cast<enum ggml_type>(raw);
        if (supported_type(type) && equal_ignoring_ascii_case(name, ggml_type_name(type))) {
            *out_type = raw;
            return 0;
        }
    }
    set_error("unsupported ggml quantization type name");
    return -2;
}

GGML_WSP_API const char * ggml_wsp_type_name(std::int32_t raw_type) {
    g_last_error.clear();
    if (!valid_type_id(raw_type)) {
        set_error("ggml type id is outside GGML_TYPE_COUNT");
        return nullptr;
    }
    const auto type = static_cast<enum ggml_type>(raw_type);
    if (!supported_type(type)) {
        set_error("ggml type is outside the WSP quantization allowlist");
        return nullptr;
    }
    return ggml_type_name(type);
}

GGML_WSP_API std::int64_t ggml_wsp_block_size(std::int32_t raw_type) {
    g_last_error.clear();
    const ggml_type_traits * traits = checked_traits(raw_type);
    return traits == nullptr ? -1 : traits->blck_size;
}

GGML_WSP_API std::size_t ggml_wsp_type_size(std::int32_t raw_type) {
    g_last_error.clear();
    const ggml_type_traits * traits = checked_traits(raw_type);
    return traits == nullptr ? 0 : traits->type_size;
}

GGML_WSP_API int ggml_wsp_block_byte_role(std::int32_t raw_type, std::size_t index) {
    g_last_error.clear();
    if (checked_traits(raw_type) == nullptr) {
        return 0;
    }
    const auto type = static_cast<enum ggml_type>(raw_type);
    const int role = block_byte_role(type, index);
    if (role == 0) {
        set_error("byte index is outside the native quant block");
    }
    return role;
}

GGML_WSP_API int ggml_wsp_dequantize_blocks(
    std::int32_t raw_type,
    const void * source,
    std::size_t source_size,
    std::size_t block_count,
    float * destination,
    std::size_t destination_count
) {
    g_last_error.clear();
    const ggml_type_traits * traits = checked_traits(raw_type);
    if (traits == nullptr) {
        return -1;
    }
    if (source == nullptr || destination == nullptr) {
        set_error("source and destination pointers are required");
        return -2;
    }
    if (!checked_region_sizes(traits, block_count, source_size, destination_count)) {
        return -3;
    }
    traits->to_float(source, destination, static_cast<std::int64_t>(destination_count));
    return 0;
}

GGML_WSP_API int ggml_wsp_dequantize_block(
    std::int32_t raw_type,
    const void * source,
    std::size_t source_size,
    float * destination,
    std::size_t destination_count
) {
    return ggml_wsp_dequantize_blocks(
        raw_type, source, source_size, 1, destination, destination_count
    );
}

GGML_WSP_API int ggml_wsp_quantize_block_ref(
    std::int32_t raw_type,
    const float * source,
    std::size_t source_count,
    void * destination,
    std::size_t destination_size
) {
    g_last_error.clear();
    const ggml_type_traits * traits = checked_traits(raw_type);
    if (traits == nullptr) {
        return -1;
    }
    if (source == nullptr || destination == nullptr) {
        set_error("source and destination pointers are required");
        return -2;
    }
    if (source_count != static_cast<std::size_t>(traits->blck_size) ||
        destination_size != traits->type_size) {
        set_error("reference quantization requires exactly one full native block");
        return -3;
    }
    traits->from_float_ref(
        source, destination, static_cast<std::int64_t>(source_count)
    );
    return 0;
}

GGML_WSP_API int ggml_wsp_validate_blocks(
    std::int32_t raw_type,
    const void * source,
    std::size_t source_size,
    std::size_t block_count,
    std::size_t * first_bad_block
) {
    g_last_error.clear();
    const ggml_type_traits * traits = checked_traits(raw_type);
    if (traits == nullptr) {
        return -1;
    }
    if (source == nullptr || first_bad_block == nullptr) {
        set_error("source and first_bad_block pointers are required");
        return -2;
    }
    const auto block_size = static_cast<std::size_t>(traits->blck_size);
    if (block_size == 0 ||
        block_count > std::numeric_limits<std::size_t>::max() / block_size) {
        set_error("logical block region size overflow");
        return -3;
    }
    const auto logical_count = block_count * block_size;
    if (!checked_region_sizes(traits, block_count, source_size, logical_count)) {
        return -3;
    }
    try {
        std::vector<float> decoded(static_cast<std::size_t>(traits->blck_size));
        std::vector<std::uint8_t> encoded(traits->type_size);
        const auto * bytes = static_cast<const std::uint8_t *>(source);
        for (std::size_t block = 0; block < block_count; ++block) {
            const void * packed = bytes + block * traits->type_size;
            traits->to_float(packed, decoded.data(), traits->blck_size);
            traits->from_float_ref(decoded.data(), encoded.data(), traits->blck_size);
            if (std::memcmp(packed, encoded.data(), traits->type_size) != 0) {
                *first_bad_block = block;
                set_error("decode/reference-reencode block identity mismatch");
                return 1;
            }
        }
    } catch (const std::bad_alloc &) {
        set_error("allocation failed during block validation");
        return -4;
    } catch (...) {
        set_error("unexpected exception during block validation");
        return -5;
    }
    *first_bad_block = std::numeric_limits<std::size_t>::max();
    return 0;
}

