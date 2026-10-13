#pragma once

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#if defined(PRAJAPATT_NATIVE_BUILD)
#define PRAJAPATT_NATIVE_API __declspec(dllexport)
#else
#define PRAJAPATT_NATIVE_API __declspec(dllimport)
#endif
#else
#define PRAJAPATT_NATIVE_API __attribute__((visibility("default")))
#endif

extern "C" {

PRAJAPATT_NATIVE_API int prajapatt_score_overlap(
    const std::uint64_t* query_ids,
    std::size_t query_count,
    const std::uint64_t* document_ids,
    std::size_t document_ids_count,
    const std::size_t* offsets,
    std::size_t document_count,
    std::uint32_t* scores) noexcept;

}
