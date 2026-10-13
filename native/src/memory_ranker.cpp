#include "prajapatt_native.h"

namespace {

bool is_strictly_increasing(
    const std::uint64_t* values,
    std::size_t count) noexcept {
    if (count > 0 && values == nullptr) {
        return false;
    }
    for (std::size_t index = 1; index < count; ++index) {
        if (values[index - 1] >= values[index]) {
            return false;
        }
    }
    return true;
}

}  // namespace

extern "C" PRAJAPATT_NATIVE_API int prajapatt_score_overlap(
    const std::uint64_t* query_ids,
    std::size_t query_count,
    const std::uint64_t* document_ids,
    std::size_t document_ids_count,
    const std::size_t* offsets,
    std::size_t document_count,
    std::uint32_t* scores) noexcept {
    if ((query_count > 0 && query_ids == nullptr) ||
        (document_ids_count > 0 && document_ids == nullptr) ||
        (document_count > 0 && (offsets == nullptr || scores == nullptr)) ||
        !is_strictly_increasing(query_ids, query_count)) {
        return 1;
    }
    if (document_count == 0) {
        return document_ids_count == 0 ? 0 : 1;
    }
    if (offsets[0] != 0 || offsets[document_count] != document_ids_count) {
        return 1;
    }

    for (std::size_t document_index = 0;
         document_index < document_count;
         ++document_index) {
        const std::size_t start = offsets[document_index];
        const std::size_t end = offsets[document_index + 1];
        if (start > end || end > document_ids_count ||
            (end > start &&
             !is_strictly_increasing(document_ids + start, end - start))) {
            return 1;
        }

        std::size_t query_index = 0;
        std::size_t document_value_index = start;
        std::uint32_t overlap = 0;
        while (query_index < query_count && document_value_index < end) {
            const std::uint64_t query_value = query_ids[query_index];
            const std::uint64_t document_value =
                document_ids[document_value_index];
            if (query_value == document_value) {
                ++overlap;
                ++query_index;
                ++document_value_index;
            } else if (query_value < document_value) {
                ++query_index;
            } else {
                ++document_value_index;
            }
        }
        scores[document_index] = overlap;
    }
    return 0;
}
