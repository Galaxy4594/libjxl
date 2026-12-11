// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/extras/common.h"

#include <jxl/codestream_header.h>
#include <jxl/types.h>

#include <cstddef>
#include <vector>

#include "lib/extras/packed_image.h"
#include "lib/jxl/base/printf_macros.h"
#include "lib/jxl/base/status.h"

namespace jxl {
namespace extras {

Status SelectFormat(const std::vector<JxlPixelFormat>& accepted_formats,
                    const JxlBasicInfo& basic_info, JxlPixelFormat* format) {
  const size_t original_bit_depth = basic_info.bits_per_sample;
  const bool original_is_float = basic_info.exponent_bits_per_sample != 0;
  size_t current_bit_depth = 0;
  bool current_is_float = false;
  for (bool drop_alpha : {false, true}) {
    if (drop_alpha && basic_info.alpha_bits == 0) continue;
    for (bool promote_gray : {false, true}) {
      if (promote_gray && basic_info.num_color_channels != 1) continue;
      if (current_bit_depth != 0) continue;
      size_t num_channels = basic_info.num_color_channels;
      if (promote_gray) num_channels = 3;
      if (!drop_alpha) num_channels += (basic_info.alpha_bits != 0 ? 1 : 0);
      for (const JxlPixelFormat& candidate : accepted_formats) {
        if (candidate.num_channels != num_channels) continue;
        JXL_RETURN_IF_ERROR(PackedImage::ValidateDataType(candidate.data_type));
        const size_t candidate_bit_depth =
            PackedImage::BitsPerChannel(candidate.data_type);
        const bool candidate_is_float =
            candidate.data_type == JXL_TYPE_FLOAT ||
            candidate.data_type == JXL_TYPE_FLOAT16;
        if (
            // Candidate bit depth is less than what we have and still enough
            (original_bit_depth <= candidate_bit_depth &&
             candidate_bit_depth < current_bit_depth) ||
            // Or larger than the too-small bit depth we currently have
            (current_bit_depth < candidate_bit_depth &&
             current_bit_depth < original_bit_depth) ||
            // Or same bit depth but better float/integer match (e.g. FLOAT16 vs
            // UINT16)
            (current_bit_depth != 0 &&
             candidate_bit_depth == current_bit_depth &&
             candidate_is_float == original_is_float &&
             current_is_float != original_is_float)) {
          *format = candidate;
          current_bit_depth = candidate_bit_depth;
          current_is_float = candidate_is_float;
        }
      }
    }
  }
  if (current_bit_depth == 0) {
    return JXL_FAILURE("no appropriate format found");
  }
  if (current_bit_depth < original_bit_depth) {
    JXL_WARNING("encoding %" PRIuS "-bit original to %" PRIuS " bits",
                original_bit_depth, current_bit_depth);
  }
  return true;
}

}  // namespace extras
}  // namespace jxl
