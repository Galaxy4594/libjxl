// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/dec_modular.h"

#include <jxl/memory_manager.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "lib/jxl/ac_strategy.h"
#include "lib/jxl/base/bits.h"
#include "lib/jxl/base/byte_order.h"
#include "lib/jxl/base/common.h"
#include "lib/jxl/base/data_parallel.h"
#include "lib/jxl/base/scope_guard.h"
#include "lib/jxl/chroma_from_luma.h"
#include "lib/jxl/dec_ans.h"
#include "lib/jxl/dec_cache.h"
#include "lib/jxl/fields.h"
#include "lib/jxl/frame_dimensions.h"
#include "lib/jxl/frame_header.h"
#include "lib/jxl/image.h"
#include "lib/jxl/image_metadata.h"
#include "lib/jxl/image_ops.h"
#include "lib/jxl/loop_filter.h"
#include "lib/jxl/modular/encoding/dec_ma.h"
#include "lib/jxl/modular/options.h"
#include "lib/jxl/quant_weights.h"
#include "lib/jxl/quantizer.h"
#include "lib/jxl/render_pipeline/render_pipeline.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "lib/jxl/dec_modular.cc"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "lib/jxl/base/compiler_specific.h"
#include "lib/jxl/base/printf_macros.h"
#include "lib/jxl/base/rect.h"
#include "lib/jxl/base/status.h"
#include "lib/jxl/compressed_dc.h"
#include "lib/jxl/epf.h"
#include "lib/jxl/modular/encoding/encoding.h"
#include "lib/jxl/modular/modular_image.h"
#include "lib/jxl/modular/transform/palette.h"
#include "lib/jxl/modular/transform/transform.h"

HWY_BEFORE_NAMESPACE();
namespace jxl {
namespace HWY_NAMESPACE {

// These templates are not found via ADL.
using hwy::HWY_NAMESPACE::Add;
using hwy::HWY_NAMESPACE::BitCast;
using hwy::HWY_NAMESPACE::Clamp;
using hwy::HWY_NAMESPACE::Combine;
using hwy::HWY_NAMESPACE::DemoteTo;
using hwy::HWY_NAMESPACE::Mul;
using hwy::HWY_NAMESPACE::Or;
using hwy::HWY_NAMESPACE::Rebind;
using hwy::HWY_NAMESPACE::RebindToUnsigned;
using hwy::HWY_NAMESPACE::ShiftLeftSame;
using hwy::HWY_NAMESPACE::ShiftRight;
using hwy::HWY_NAMESPACE::ShiftRightSame;
using hwy::HWY_NAMESPACE::StoreInterleaved2;
using hwy::HWY_NAMESPACE::StoreInterleaved3;
using hwy::HWY_NAMESPACE::StoreInterleaved4;
using hwy::HWY_NAMESPACE::Sub;
using hwy::HWY_NAMESPACE::Twice;

void FusedInvYCoCgRowU8(const size_t xsize,
                        const pixel_type* const JXL_RESTRICT y_in,
                        const pixel_type* const JXL_RESTRICT co_in,
                        const pixel_type* const JXL_RESTRICT cg_in,
                        const pixel_type* const JXL_RESTRICT a_in,
                        const size_t out_nc, uint8_t* const JXL_RESTRICT out) {
  const HWY_FULL(pixel_type) di;
  const Rebind<uint8_t, decltype(di)> du8;
  const size_t N = Lanes(di);
  const auto v255_u8 = Set(du8, 255);
  auto inv_ycocg = [&](size_t off, hwy::HWY_NAMESPACE::VFromD<decltype(du8)>& r,
                       hwy::HWY_NAMESPACE::VFromD<decltype(du8)>& g,
                       hwy::HWY_NAMESPACE::VFromD<decltype(du8)>& b) {
    auto Y = Load(di, y_in + off);
    auto Co = Load(di, co_in + off);
    auto Cg = Load(di, cg_in + off);
    auto tmp = Sub(Y, ShiftRight<1>(Cg));
    auto G = Add(Cg, tmp);
    auto B = Sub(tmp, ShiftRight<1>(Co));
    auto R = Add(B, Co);
    r = DemoteTo(du8, R);
    g = DemoteTo(du8, G);
    b = DemoteTo(du8, B);
  };
  size_t x = 0;
  if (out_nc == 3) {
#if HWY_TARGET != HWY_SCALAR
    const Twice<decltype(du8)> du8_2x;
    const Twice<decltype(du8_2x)> du8_4x;
    for (; x + 4 * N <= xsize; x += 4 * N) {
      hwy::HWY_NAMESPACE::VFromD<decltype(du8)> r0, g0, b0, r1, g1, b1, r2, g2,
          b2, r3, g3, b3;
      inv_ycocg(x + 0 * N, r0, g0, b0);
      inv_ycocg(x + 1 * N, r1, g1, b1);
      inv_ycocg(x + 2 * N, r2, g2, b2);
      inv_ycocg(x + 3 * N, r3, g3, b3);
      auto R = Combine(du8_4x, Combine(du8_2x, r3, r2), Combine(du8_2x, r1, r0));
      auto G = Combine(du8_4x, Combine(du8_2x, g3, g2), Combine(du8_2x, g1, g0));
      auto B = Combine(du8_4x, Combine(du8_2x, b3, b2), Combine(du8_2x, b1, b0));
      StoreInterleaved3(R, G, B, du8_4x, out + 3 * x);
    }
#endif
    for (; x + N <= xsize; x += N) {
      hwy::HWY_NAMESPACE::VFromD<decltype(du8)> r0, g0, b0;
      inv_ycocg(x, r0, g0, b0);
      StoreInterleaved3(r0, g0, b0, du8, out + 3 * x);
    }
    for (; x < xsize; x++) {
      pixel_type Y = y_in[x];
      pixel_type Co = co_in[x];
      pixel_type Cg = cg_in[x];
      pixel_type tmp = PixelAdd(Y, -(Cg >> 1));
      pixel_type G = PixelAdd(Cg, tmp);
      pixel_type B = PixelAdd(tmp, -(Co >> 1));
      pixel_type R = PixelAdd(B, Co);
      out[3 * x + 0] = static_cast<uint8_t>(Clamp1<pixel_type>(R, 0, 255));
      out[3 * x + 1] = static_cast<uint8_t>(Clamp1<pixel_type>(G, 0, 255));
      out[3 * x + 2] = static_cast<uint8_t>(Clamp1<pixel_type>(B, 0, 255));
    }
  } else {
#if HWY_TARGET != HWY_SCALAR
    const Twice<decltype(du8)> du8_2x;
    const Twice<decltype(du8_2x)> du8_4x;
    const auto v255_4x = Set(du8_4x, 255);
    for (; x + 4 * N <= xsize; x += 4 * N) {
      hwy::HWY_NAMESPACE::VFromD<decltype(du8)> r0, g0, b0, r1, g1, b1, r2, g2,
          b2, r3, g3, b3;
      inv_ycocg(x + 0 * N, r0, g0, b0);
      inv_ycocg(x + 1 * N, r1, g1, b1);
      inv_ycocg(x + 2 * N, r2, g2, b2);
      inv_ycocg(x + 3 * N, r3, g3, b3);
      auto R = Combine(du8_4x, Combine(du8_2x, r3, r2), Combine(du8_2x, r1, r0));
      auto G = Combine(du8_4x, Combine(du8_2x, g3, g2), Combine(du8_2x, g1, g0));
      auto B = Combine(du8_4x, Combine(du8_2x, b3, b2), Combine(du8_2x, b1, b0));
      auto A = a_in ? Combine(du8_4x,
                              Combine(du8_2x, DemoteTo(du8, Load(di, a_in + x + 3 * N)),
                                      DemoteTo(du8, Load(di, a_in + x + 2 * N))),
                              Combine(du8_2x, DemoteTo(du8, Load(di, a_in + x + 1 * N)),
                                      DemoteTo(du8, Load(di, a_in + x + 0 * N))))
                    : v255_4x;
      StoreInterleaved4(R, G, B, A, du8_4x, out + 4 * x);
    }
#endif
    for (; x + N <= xsize; x += N) {
      hwy::HWY_NAMESPACE::VFromD<decltype(du8)> r0, g0, b0;
      inv_ycocg(x, r0, g0, b0);
      auto A = a_in ? DemoteTo(du8, Load(di, a_in + x)) : v255_u8;
      StoreInterleaved4(r0, g0, b0, A, du8, out + 4 * x);
    }
    for (; x < xsize; x++) {
      pixel_type Y = y_in[x];
      pixel_type Co = co_in[x];
      pixel_type Cg = cg_in[x];
      pixel_type tmp = PixelAdd(Y, -(Cg >> 1));
      pixel_type G = PixelAdd(Cg, tmp);
      pixel_type B = PixelAdd(tmp, -(Co >> 1));
      pixel_type R = PixelAdd(B, Co);
      out[4 * x + 0] = static_cast<uint8_t>(Clamp1<pixel_type>(R, 0, 255));
      out[4 * x + 1] = static_cast<uint8_t>(Clamp1<pixel_type>(G, 0, 255));
      out[4 * x + 2] = static_cast<uint8_t>(Clamp1<pixel_type>(B, 0, 255));
      out[4 * x + 3] =
          a_in ? static_cast<uint8_t>(Clamp1<pixel_type>(a_in[x], 0, 255))
               : 255;
    }
  }
}

void FusedInvYCoCgRowU16(const size_t xsize,
                         const pixel_type* const JXL_RESTRICT y_in,
                         const pixel_type* const JXL_RESTRICT co_in,
                         const pixel_type* const JXL_RESTRICT cg_in,
                         const pixel_type* const JXL_RESTRICT a_in,
                         const size_t out_nc, const bool swap_endian,
                         uint16_t* const JXL_RESTRICT out) {
  const HWY_FULL(pixel_type) di;
  const RebindToUnsigned<decltype(di)> du32;
  const Rebind<uint16_t, decltype(di)> du16;
  const size_t N = Lanes(di);
  const auto vzero = Zero(di);
  const auto vmax = Set(di, 65535);
  const auto v65535_u16 = Set(du16, 65535);
  auto maybe_swap = [&](hwy::HWY_NAMESPACE::VFromD<decltype(du16)> v) {
    return swap_endian ? Or(ShiftRightSame(v, 8), ShiftLeftSame(v, 8)) : v;
  };
  auto maybe_swap_scalar = [&](uint16_t v) -> uint16_t {
    return swap_endian ? JXL_BSWAP16(v) : v;
  };
  size_t x = 0;
  if (out_nc == 3) {
    for (; x + N <= xsize; x += N) {
      auto Y = Load(di, y_in + x);
      auto Co = Load(di, co_in + x);
      auto Cg = Load(di, cg_in + x);
      auto tmp = Sub(Y, ShiftRight<1>(Cg));
      auto G = Clamp(Add(Cg, tmp), vzero, vmax);
      auto B = Sub(tmp, ShiftRight<1>(Co));
      auto R = Clamp(Add(B, Co), vzero, vmax);
      B = Clamp(B, vzero, vmax);
      StoreInterleaved3(maybe_swap(DemoteTo(du16, BitCast(du32, R))),
                        maybe_swap(DemoteTo(du16, BitCast(du32, G))),
                        maybe_swap(DemoteTo(du16, BitCast(du32, B))), du16,
                        out + 3 * x);
    }
    for (; x < xsize; x++) {
      pixel_type Y = y_in[x];
      pixel_type Co = co_in[x];
      pixel_type Cg = cg_in[x];
      pixel_type tmp = PixelAdd(Y, -(Cg >> 1));
      pixel_type G = PixelAdd(Cg, tmp);
      pixel_type B = PixelAdd(tmp, -(Co >> 1));
      pixel_type R = PixelAdd(B, Co);
      out[3 * x + 0] = maybe_swap_scalar(
          static_cast<uint16_t>(Clamp1<pixel_type>(R, 0, 65535)));
      out[3 * x + 1] = maybe_swap_scalar(
          static_cast<uint16_t>(Clamp1<pixel_type>(G, 0, 65535)));
      out[3 * x + 2] = maybe_swap_scalar(
          static_cast<uint16_t>(Clamp1<pixel_type>(B, 0, 65535)));
    }
  } else {
    for (; x + N <= xsize; x += N) {
      auto Y = Load(di, y_in + x);
      auto Co = Load(di, co_in + x);
      auto Cg = Load(di, cg_in + x);
      auto tmp = Sub(Y, ShiftRight<1>(Cg));
      auto G = Clamp(Add(Cg, tmp), vzero, vmax);
      auto B = Sub(tmp, ShiftRight<1>(Co));
      auto R = Clamp(Add(B, Co), vzero, vmax);
      B = Clamp(B, vzero, vmax);
      auto A = a_in ? maybe_swap(DemoteTo(
                          du16, BitCast(du32, Clamp(Load(di, a_in + x), vzero,
                                                    vmax))))
                    : v65535_u16;
      StoreInterleaved4(maybe_swap(DemoteTo(du16, BitCast(du32, R))),
                        maybe_swap(DemoteTo(du16, BitCast(du32, G))),
                        maybe_swap(DemoteTo(du16, BitCast(du32, B))), A, du16,
                        out + 4 * x);
    }
    for (; x < xsize; x++) {
      pixel_type Y = y_in[x];
      pixel_type Co = co_in[x];
      pixel_type Cg = cg_in[x];
      pixel_type tmp = PixelAdd(Y, -(Cg >> 1));
      pixel_type G = PixelAdd(Cg, tmp);
      pixel_type B = PixelAdd(tmp, -(Co >> 1));
      pixel_type R = PixelAdd(B, Co);
      out[4 * x + 0] = maybe_swap_scalar(
          static_cast<uint16_t>(Clamp1<pixel_type>(R, 0, 65535)));
      out[4 * x + 1] = maybe_swap_scalar(
          static_cast<uint16_t>(Clamp1<pixel_type>(G, 0, 65535)));
      out[4 * x + 2] = maybe_swap_scalar(
          static_cast<uint16_t>(Clamp1<pixel_type>(B, 0, 65535)));
      out[4 * x + 3] =
          a_in ? maybe_swap_scalar(
                     static_cast<uint16_t>(Clamp1<pixel_type>(a_in[x], 0, 65535)))
               : 65535;
    }
  }
}

void DirectIntRowU8(const size_t xsize,
                    const pixel_type* const JXL_RESTRICT c0,
                    const pixel_type* const JXL_RESTRICT c1,
                    const pixel_type* const JXL_RESTRICT c2,
                    const pixel_type* const JXL_RESTRICT a_in,
                    const size_t out_nc, uint8_t* const JXL_RESTRICT out) {
  const HWY_FULL(pixel_type) di;
  const RebindToUnsigned<decltype(di)> du32;
  const Rebind<uint8_t, decltype(di)> du8;
  const size_t N = Lanes(di);
  const auto vzero = Zero(di);
  const auto vmax = Set(di, 255);
  const auto v255_u8 = Set(du8, 255);
  auto load_u8 = [&](const pixel_type* p, size_t x) {
    return DemoteTo(du8, BitCast(du32, Clamp(LoadU(di, p + x), vzero, vmax)));
  };
  size_t x = 0;
  if (out_nc == 1) {
    for (; x + N <= xsize; x += N) {
      StoreU(load_u8(c0, x), du8, out + x);
    }
    for (; x < xsize; x++) {
      out[x] = static_cast<uint8_t>(Clamp1<pixel_type>(c0[x], 0, 255));
    }
  } else if (out_nc == 2) {
    for (; x + N <= xsize; x += N) {
      auto A = a_in ? load_u8(a_in, x) : v255_u8;
      StoreInterleaved2(load_u8(c0, x), A, du8, out + 2 * x);
    }
    for (; x < xsize; x++) {
      out[2 * x + 0] = static_cast<uint8_t>(Clamp1<pixel_type>(c0[x], 0, 255));
      out[2 * x + 1] =
          a_in ? static_cast<uint8_t>(Clamp1<pixel_type>(a_in[x], 0, 255))
               : 255;
    }
  } else if (out_nc == 3) {
    const pixel_type* p1 = c1 ? c1 : c0;
    const pixel_type* p2 = c2 ? c2 : c0;
    for (; x + N <= xsize; x += N) {
      StoreInterleaved3(load_u8(c0, x), load_u8(p1, x), load_u8(p2, x), du8,
                        out + 3 * x);
    }
    for (; x < xsize; x++) {
      out[3 * x + 0] = static_cast<uint8_t>(Clamp1<pixel_type>(c0[x], 0, 255));
      out[3 * x + 1] = static_cast<uint8_t>(Clamp1<pixel_type>(p1[x], 0, 255));
      out[3 * x + 2] = static_cast<uint8_t>(Clamp1<pixel_type>(p2[x], 0, 255));
    }
  } else {
    const pixel_type* p1 = c1 ? c1 : c0;
    const pixel_type* p2 = c2 ? c2 : c0;
    for (; x + N <= xsize; x += N) {
      auto A = a_in ? load_u8(a_in, x) : v255_u8;
      StoreInterleaved4(load_u8(c0, x), load_u8(p1, x), load_u8(p2, x), A, du8,
                        out + 4 * x);
    }
    for (; x < xsize; x++) {
      out[4 * x + 0] = static_cast<uint8_t>(Clamp1<pixel_type>(c0[x], 0, 255));
      out[4 * x + 1] = static_cast<uint8_t>(Clamp1<pixel_type>(p1[x], 0, 255));
      out[4 * x + 2] = static_cast<uint8_t>(Clamp1<pixel_type>(p2[x], 0, 255));
      out[4 * x + 3] =
          a_in ? static_cast<uint8_t>(Clamp1<pixel_type>(a_in[x], 0, 255))
               : 255;
    }
  }
}

void DirectIntRowU16(const size_t xsize,
                     const pixel_type* const JXL_RESTRICT c0,
                     const pixel_type* const JXL_RESTRICT c1,
                     const pixel_type* const JXL_RESTRICT c2,
                     const pixel_type* const JXL_RESTRICT a_in,
                     const size_t out_nc, const bool swap_endian,
                     uint16_t* const JXL_RESTRICT out) {
  const HWY_FULL(pixel_type) di;
  const RebindToUnsigned<decltype(di)> du32;
  const Rebind<uint16_t, decltype(di)> du16;
  const size_t N = Lanes(di);
  const auto vzero = Zero(di);
  const auto vmax = Set(di, 65535);
  const auto v65535_u16 = Set(du16, 65535);
  auto load_u16 = [&](const pixel_type* p, size_t x) {
    auto v = DemoteTo(du16, BitCast(du32, Clamp(LoadU(di, p + x), vzero, vmax)));
    return swap_endian ? Or(ShiftRightSame(v, 8), ShiftLeftSame(v, 8)) : v;
  };
  auto sc = [&](pixel_type val) -> uint16_t {
    uint16_t u = static_cast<uint16_t>(Clamp1<pixel_type>(val, 0, 65535));
    return swap_endian ? JXL_BSWAP16(u) : u;
  };
  size_t x = 0;
  if (out_nc == 1) {
    for (; x + N <= xsize; x += N) {
      StoreU(load_u16(c0, x), du16, out + x);
    }
    for (; x < xsize; x++) out[x] = sc(c0[x]);
  } else if (out_nc == 2) {
    for (; x + N <= xsize; x += N) {
      auto A = a_in ? load_u16(a_in, x) : v65535_u16;
      StoreInterleaved2(load_u16(c0, x), A, du16, out + 2 * x);
    }
    for (; x < xsize; x++) {
      out[2 * x + 0] = sc(c0[x]);
      out[2 * x + 1] = a_in ? sc(a_in[x]) : 65535;
    }
  } else if (out_nc == 3) {
    const pixel_type* p1 = c1 ? c1 : c0;
    const pixel_type* p2 = c2 ? c2 : c0;
    for (; x + N <= xsize; x += N) {
      StoreInterleaved3(load_u16(c0, x), load_u16(p1, x), load_u16(p2, x), du16,
                        out + 3 * x);
    }
    for (; x < xsize; x++) {
      out[3 * x + 0] = sc(c0[x]);
      out[3 * x + 1] = sc(p1[x]);
      out[3 * x + 2] = sc(p2[x]);
    }
  } else {
    const pixel_type* p1 = c1 ? c1 : c0;
    const pixel_type* p2 = c2 ? c2 : c0;
    for (; x + N <= xsize; x += N) {
      auto A = a_in ? load_u16(a_in, x) : v65535_u16;
      StoreInterleaved4(load_u16(c0, x), load_u16(p1, x), load_u16(p2, x), A,
                        du16, out + 4 * x);
    }
    for (; x < xsize; x++) {
      out[4 * x + 0] = sc(c0[x]);
      out[4 * x + 1] = sc(p1[x]);
      out[4 * x + 2] = sc(p2[x]);
      out[4 * x + 3] = a_in ? sc(a_in[x]) : 65535;
    }
  }
}

void MultiplySum(const size_t xsize,
                 const pixel_type* const JXL_RESTRICT row_in,
                 const pixel_type* const JXL_RESTRICT row_in_Y,
                 const float factor, float* const JXL_RESTRICT row_out) {
  const HWY_FULL(float) df;
  const Rebind<pixel_type, HWY_FULL(float)> di;  // assumes pixel_type <= float
  const auto factor_v = Set(df, factor);
  for (size_t x = 0; x < xsize; x += Lanes(di)) {
    const auto in = Add(Load(di, row_in + x), Load(di, row_in_Y + x));
    const auto out = Mul(ConvertTo(df, in), factor_v);
    Store(out, df, row_out + x);
  }
}

void RgbFromSingle(const size_t xsize,
                   const pixel_type* const JXL_RESTRICT row_in,
                   const float factor, float* out_r, float* out_g,
                   float* out_b) {
  const HWY_FULL(float) df;
  const Rebind<pixel_type, HWY_FULL(float)> di;  // assumes pixel_type <= float

  const auto factor_v = Set(df, factor);
  for (size_t x = 0; x < xsize; x += Lanes(di)) {
    const auto in = Load(di, row_in + x);
    const auto out = Mul(ConvertTo(df, in), factor_v);
    Store(out, df, out_r + x);
    Store(out, df, out_g + x);
    Store(out, df, out_b + x);
  }
}

void SingleFromSingle(const size_t xsize,
                      const pixel_type* const JXL_RESTRICT row_in,
                      const float factor, float* row_out) {
  const HWY_FULL(float) df;
  const Rebind<pixel_type, HWY_FULL(float)> di;  // assumes pixel_type <= float

  const auto factor_v = Set(df, factor);
  for (size_t x = 0; x < xsize; x += Lanes(di)) {
    const auto in = Load(di, row_in + x);
    const auto out = Mul(ConvertTo(df, in), factor_v);
    Store(out, df, row_out + x);
  }
}
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace jxl
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace jxl {
HWY_EXPORT(MultiplySum);          // Local function
HWY_EXPORT(RgbFromSingle);        // Local function
HWY_EXPORT(SingleFromSingle);     // Local function
HWY_EXPORT(FusedInvYCoCgRowU8);   // Local function
HWY_EXPORT(FusedInvYCoCgRowU16);  // Local function
HWY_EXPORT(DirectIntRowU8);       // Local function
HWY_EXPORT(DirectIntRowU16);      // Local function

// Slow conversion using double precision multiplication, only
// needed when the bit depth is too high for single precision
void SingleFromSingleAccurate(const size_t xsize,
                              const pixel_type* const JXL_RESTRICT row_in,
                              const double factor, float* row_out) {
  for (size_t x = 0; x < xsize; x++) {
    row_out[x] = row_in[x] * factor;
  }
}

// convert custom [bits]-bit float (with [exp_bits] exponent bits) stored as int
// back to binary32 float
Status int_to_float(const pixel_type* const JXL_RESTRICT row_in,
                    float* const JXL_RESTRICT row_out, const size_t xsize,
                    const int bits, const int exp_bits) {
  static_assert(sizeof(pixel_type) == sizeof(float), "32-bit input is assumed");
  if (bits == 32) {
    JXL_ENSURE(exp_bits == 8);
    memcpy(row_out, row_in, xsize * sizeof(float));
    return true;
  }
  int exp_bias = (1 << (exp_bits - 1)) - 1;
  int sign_shift = bits - 1;
  int mant_bits = bits - exp_bits - 1;
  int mant_shift = 23 - mant_bits;
  for (size_t x = 0; x < xsize; ++x) {
    uint32_t f;
    memcpy(&f, &row_in[x], 4);
    int signbit = (f >> sign_shift);
    f &= (1 << sign_shift) - 1;
    if (f == 0) {
      row_out[x] = (signbit ? -0.f : 0.f);
      continue;
    }
    int exp = (f >> mant_bits);
    int mantissa = (f & ((1 << mant_bits) - 1));
    if (exp == (1 << exp_bits) - 1) {
      // NaN or infinity
      f = (signbit ? 0x80000000 : 0);
      f |= 0b11111111 << 23;
      f |= mantissa << mant_shift;
      memcpy(&row_out[x], &f, 4);
      continue;
    }
    mantissa <<= mant_shift;
    // Try to normalize only if there is space for maneuver.
    if (exp == 0 && exp_bits < 8) {
      // subnormal number
      while ((mantissa & 0x800000) == 0) {
        mantissa <<= 1;
        exp--;
      }
      exp++;
      // remove leading 1 because it is implicit now
      mantissa &= 0x7fffff;
    }
    exp -= exp_bias;
    // broke up the arbitrary float into its parts, now reassemble into
    // binary32
    exp += 127;
    JXL_ENSURE(exp >= 0);
    f = (signbit ? 0x80000000 : 0);
    f |= (exp << 23);
    f |= mantissa;
    memcpy(&row_out[x], &f, 4);
  }
  return true;
}

#if JXL_DEBUG_V_LEVEL >= 1
std::string ModularStreamId::DebugString() const {
  std::ostringstream os;
  os << (kind == Kind::GlobalData   ? "ModularGlobal"
         : kind == Kind::VarDCTDC   ? "VarDCTDC"
         : kind == Kind::ModularDC  ? "ModularDC"
         : kind == Kind::ACMetadata ? "ACMeta"
         : kind == Kind::QuantTable ? "QuantTable"
         : kind == Kind::ModularAC  ? "ModularAC"
                                    : "");
  if (kind == Kind::VarDCTDC || kind == Kind::ModularDC ||
      kind == Kind::ACMetadata || kind == Kind::ModularAC) {
    os << " group " << group_id;
  }
  if (kind == Kind::ModularAC) {
    os << " pass " << pass_id;
  }
  if (kind == Kind::QuantTable) {
    os << " " << quant_table_id;
  }
  return os.str();
}
#endif

Status ModularFrameDecoder::DecodeGlobalInfo(BitReader* reader,
                                             const FrameHeader& frame_header,
                                             bool allow_truncated_group) {
  JxlMemoryManager* memory_manager = this->memory_manager();
  bool decode_color = frame_header.encoding == FrameEncoding::kModular;
  const auto& metadata = frame_header.nonserialized_metadata->m;
  bool is_gray = metadata.color_encoding.IsGray();
  size_t nb_chans = 3;
  if (is_gray && frame_header.color_transform == ColorTransform::kNone) {
    nb_chans = 1;
  }
  do_color = decode_color;
  size_t nb_extra = metadata.extra_channel_info.size();
  bool has_tree = static_cast<bool>(reader->ReadBits(1));
  if (!allow_truncated_group ||
      reader->TotalBitsConsumed() < reader->TotalBytes() * kBitsPerByte) {
    if (has_tree) {
      size_t tree_size_limit =
          std::min(static_cast<size_t>(1 << 22),
                   1024 + frame_dim.xsize * frame_dim.ysize *
                              (nb_chans + nb_extra) / 16);
      JXL_RETURN_IF_ERROR(
          DecodeTree(memory_manager, reader, &tree, tree_size_limit));
      JXL_RETURN_IF_ERROR(DecodeHistograms(
          memory_manager, reader, (tree.size() + 1) / 2, &code, &context_map));
    }
  }
  if (!do_color) nb_chans = 0;

  bool fp = metadata.bit_depth.floating_point_sample;

  // bits_per_sample is just metadata for XYB images.
  if (metadata.bit_depth.bits_per_sample >= 32 && do_color &&
      frame_header.color_transform != ColorTransform::kXYB) {
    if (metadata.bit_depth.bits_per_sample == 32 && fp == false) {
      return JXL_FAILURE("uint32_t not supported in dec_modular");
    } else if (metadata.bit_depth.bits_per_sample > 32) {
      return JXL_FAILURE("bits_per_sample > 32 not supported");
    }
  }

  JXL_ASSIGN_OR_RETURN(
      Image gi, Image::Create(memory_manager, frame_dim.xsize, frame_dim.ysize,
                              metadata.bit_depth.bits_per_sample, 0));
  gi.channel.reserve(nb_chans + nb_extra);
  for (size_t i = 0; i < nb_chans + nb_extra; i++) {
    Channel c = Channel::CreateEmpty(memory_manager, frame_dim.xsize,
                                     frame_dim.ysize);
    c.component = static_cast<int>(i);
    gi.channel.emplace_back(std::move(c));
  }

  all_same_shift = true;
  if (frame_header.color_transform == ColorTransform::kYCbCr) {
    for (size_t c = 0; c < nb_chans; c++) {
      gi.channel[c].hshift = frame_header.chroma_subsampling.HShift(c);
      gi.channel[c].vshift = frame_header.chroma_subsampling.VShift(c);
      gi.channel[c].w = DivCeil(frame_dim.xsize, 1 << gi.channel[c].hshift);
      gi.channel[c].h = DivCeil(frame_dim.ysize, 1 << gi.channel[c].vshift);
      if (gi.channel[c].hshift != gi.channel[0].hshift ||
          gi.channel[c].vshift != gi.channel[0].vshift)
        all_same_shift = false;
    }
  }

  for (size_t ec = 0, c = nb_chans; ec < nb_extra; ec++, c++) {
    size_t ecups = frame_header.extra_channel_upsampling[ec];
    gi.channel[c].w = DivCeil(frame_dim.xsize_upsampled, ecups);
    gi.channel[c].h = DivCeil(frame_dim.ysize_upsampled, ecups);
    gi.channel[c].hshift = gi.channel[c].vshift =
        CeilLog2Nonzero(ecups) - CeilLog2Nonzero(frame_header.upsampling);
    if (gi.channel[c].hshift != gi.channel[0].hshift ||
        gi.channel[c].vshift != gi.channel[0].vshift)
      all_same_shift = false;
  }

  JXL_DEBUG_V(6, "DecodeGlobalInfo: full_image (w/o transforms) %s",
              gi.DebugString().c_str());
  ModularOptions options;
  options.max_chan_size = frame_dim.group_dim;
  options.group_dim = frame_dim.group_dim;
  Status dec_status = ModularGenericDecompress(
      reader, gi, &global_header, ModularStreamId::Global().ID(frame_dim),
      &options,
      /*undo_transforms=*/false, &tree, &code, &context_map,
      allow_truncated_group);
  if (!allow_truncated_group) JXL_RETURN_IF_ERROR(dec_status);
  if (dec_status.IsFatalError()) {
    return JXL_FAILURE("Failed to decode global modular info");
  }

  // TODO(eustas): are we sure this can be done after partial decode?
  have_something = false;
  for (size_t c = 0; c < gi.channel.size(); c++) {
    Channel& gic = gi.channel[c];
    if (c >= gi.nb_meta_channels && gic.w <= frame_dim.group_dim &&
        gic.h <= frame_dim.group_dim)
      have_something = true;
  }
  // move global transforms to groups if possible
  if (!have_something && all_same_shift) {
    if (gi.transform.size() == 1 && gi.transform[0].id == TransformId::kRCT) {
      global_transform = gi.transform;
      gi.transform.clear();
    } else if (gi.transform.size() == 1 &&
               gi.transform[0].id == TransformId::kPalette &&
               gi.transform[0].nb_deltas == 0 &&
               gi.transform[0].predictor == Predictor::Zero &&
               gi.transform[0].begin_c == 0 && gi.nb_meta_channels == 1 &&
               gi.channel.size() >= 2 && gi.channel[0].w > 0 &&
               gi.channel[0].h == gi.transform[0].num_c) {
      global_palette_ = std::move(gi.channel[0].plane);
      global_palette_num_c_ = gi.transform[0].num_c;
      global_transform = gi.transform;
      gi.transform.clear();
    }
  }
  // Only allocate full-image planes if MaybeDropFullImage() will keep them.
  const bool will_drop_full_image =
      gi.transform.empty() && !have_something && all_same_shift;
  if (!will_drop_full_image) {
    for (auto& ch : gi.channel) {
      JXL_RETURN_IF_ERROR(ch.EnsureAllocated());
    }
  }
  full_image = std::move(gi);
  JXL_DEBUG_V(6, "DecodeGlobalInfo: full_image (with transforms) %s",
              full_image.DebugString().c_str());
  return dec_status;
}

namespace {

Status DirectImageToOutput(const FrameHeader& frame_header, const Image& gi,
                           const Rect& dst_rect,
                           const PassesDecoderState* dec_state,
                           ThreadPool* pool) {
  const auto* metadata = frame_header.nonserialized_metadata;
  const bool is_gray = metadata->m.color_encoding.IsGray();
  const bool has_alpha = metadata->m.HasAlpha();
  const ImageOutput& out = dec_state->main_output;
  const size_t out_nc = out.format.num_channels;
  const bool is_u8 = (out.format.data_type == JXL_TYPE_UINT8);
  const bool swap_endian = SwapEndianness(out.format.endianness);
  const size_t xsize = std::min(dst_rect.xsize(), gi.w);
  const size_t ysize = std::min(dst_rect.ysize(), gi.h);
  const size_t req_color = is_gray ? 1u : 3u;
  if (gi.channel.size() < req_color) {
    return JXL_FAILURE("Insufficient modular channels for direct output");
  }
  const size_t c_alpha = is_gray ? 1 : 3;
  const bool use_alpha =
      has_alpha && (out_nc == 2 || out_nc == 4) && c_alpha < gi.channel.size();
  for (size_t c = 0; c < req_color; c++) {
    if (gi.channel[c].w < xsize || gi.channel[c].h < ysize) {
      return JXL_FAILURE("Modular channel dimensions smaller than output rect");
    }
  }
  if (use_alpha &&
      (gi.channel[c_alpha].w < xsize || gi.channel[c_alpha].h < ysize)) {
    return JXL_FAILURE("Modular alpha dimensions smaller than output rect");
  }
  const size_t elem_size = is_u8 ? 1u : 2u;
  uint8_t* const base_out =
      reinterpret_cast<uint8_t*>(out.buffer) +
      dst_rect.y0() * out.stride + dst_rect.x0() * out_nc * elem_size;
  const size_t stride = out.stride;

  const auto process_row = [&](const uint32_t task, size_t) -> Status {
    const size_t y = task;
    const pixel_type* c0 = gi.channel[0].Row(y);
    const pixel_type* c1 = is_gray ? nullptr : gi.channel[1].Row(y);
    const pixel_type* c2 = is_gray ? nullptr : gi.channel[2].Row(y);
    const pixel_type* a_in = use_alpha ? gi.channel[c_alpha].Row(y) : nullptr;
    if (is_u8) {
      HWY_DYNAMIC_DISPATCH(DirectIntRowU8)
      (xsize, c0, c1, c2, a_in, out_nc, base_out + y * stride);
    } else {
      HWY_DYNAMIC_DISPATCH(DirectIntRowU16)
      (xsize, c0, c1, c2, a_in, out_nc, swap_endian,
       reinterpret_cast<uint16_t*>(base_out + y * stride));
    }
    return true;
  };
  return RunOnPool(pool, 0, ysize, ThreadPool::NoInit, process_row,
                   "DirectModularIntToOut");
}

Status ApplyGroupPalette(Image& gi, const Plane<pixel_type>& palette_plane,
                         uint32_t num_c, JxlMemoryManager* memory_manager) {
  JXL_ENSURE(!gi.channel.empty());
  const size_t w = gi.channel[0].w;
  const size_t h = gi.channel[0].h;
  const int nb = static_cast<int>(num_c);
  const int pal_w = static_cast<int>(palette_plane.xsize());
  const ptrdiff_t pal_onerow = palette_plane.PixelsPerRow();
  const pixel_type* const JXL_RESTRICT p_palette = palette_plane.Row(0);
  const int bit_depth = std::min(gi.bitdepth, 24);
  for (int i = 1; i < nb; i++) {
    JXL_ASSIGN_OR_RETURN(
        Channel c, Channel::Create(memory_manager, w, h, gi.channel[0].hshift,
                                   gi.channel[0].vshift));
    gi.channel.insert(gi.channel.begin() + 1, std::move(c));
  }
  if (w == 0) return true;
  if (nb == 1) {
    for (size_t y = 0; y < h; y++) {
      pixel_type* JXL_RESTRICT p = gi.channel[0].Row(y);
      for (size_t x = 0; x < w; x++) {
        const int idx = Clamp1<int>(p[x], 0, pal_w - 1);
        p[x] = p_palette[idx];
      }
    }
  } else {
    pixel_type* p_out_stack[8];
    std::vector<pixel_type*> p_out_vec;
    pixel_type** p_out = p_out_stack;
    if (nb > 8) {
      p_out_vec.resize(nb);
      p_out = p_out_vec.data();
    }
    for (size_t y = 0; y < h; y++) {
      const pixel_type* p_index = gi.channel[0].Row(y);
      for (int c = 0; c < nb; c++) p_out[c] = gi.channel[c].Row(y);
      for (size_t x = 0; x < w; x++) {
        const int idx = p_index[x];
        if (JXL_LIKELY(static_cast<uint32_t>(idx) <
                       static_cast<uint32_t>(pal_w))) {
          for (int c = 0; c < nb; c++) {
            p_out[c][x] = p_palette[c * pal_onerow + idx];
          }
        } else {
          for (int c = 0; c < nb; c++) {
            p_out[c][x] = palette_internal::GetPaletteValue(
                p_palette, idx, c, pal_w, pal_onerow, bit_depth);
          }
        }
      }
    }
  }
  return true;
}

Status DirectPaletteToOutput(const FrameHeader& frame_header, const Image& gi,
                             const Plane<pixel_type>& palette_plane,
                             uint32_t pal_nc, const Rect& dst_rect,
                             const PassesDecoderState* dec_state) {
  const auto* metadata = frame_header.nonserialized_metadata;
  const bool is_gray = metadata->m.color_encoding.IsGray();
  const bool has_alpha = metadata->m.HasAlpha();
  const ImageOutput& out = dec_state->main_output;
  const size_t out_nc = out.format.num_channels;
  const bool is_u8 = (out.format.data_type == JXL_TYPE_UINT8);
  const bool swap_endian = SwapEndianness(out.format.endianness);
  const size_t xsize = std::min(dst_rect.xsize(), gi.w);
  const size_t ysize = std::min(dst_rect.ysize(), gi.h);
  const int pal_w = static_cast<int>(palette_plane.xsize());
  const ptrdiff_t pal_onerow = palette_plane.PixelsPerRow();
  const pixel_type* const JXL_RESTRICT p_palette = palette_plane.Row(0);
  const int bit_depth = std::min(gi.bitdepth, 24);
  const size_t elem_size = is_u8 ? 1u : 2u;
  uint8_t* const base_out =
      reinterpret_cast<uint8_t*>(out.buffer) +
      dst_rect.y0() * out.stride + dst_rect.x0() * out_nc * elem_size;
  const size_t stride = out.stride;

  // Separate alpha channel if palette only covers color channels.
  const bool sep_alpha =
      has_alpha && (out_nc == 2 || out_nc == 4) &&
      pal_nc == (is_gray ? 1u : 3u) && gi.channel.size() >= 2;
  const bool pal_has_alpha =
      has_alpha && (out_nc == 2 || out_nc == 4) &&
      pal_nc == (is_gray ? 2u : 4u);

  if (is_u8) {
    // Pre-pack up to 512 entries on stack (2 KiB) for fast L1D lookup.
    constexpr int kStackPal = 512;
    uint32_t stack_lut[kStackPal];
    std::vector<uint32_t> heap_lut;
    uint32_t* lut = stack_lut;
    if (pal_w > kStackPal) {
      heap_lut.resize(pal_w);
      lut = heap_lut.data();
    }
    const pixel_type* p0 = palette_plane.Row(0);
    const pixel_type* p1 = (!is_gray && pal_nc >= 3) ? palette_plane.Row(1) : p0;
    const pixel_type* p2 = (!is_gray && pal_nc >= 3) ? palette_plane.Row(2) : p0;
    const pixel_type* pa =
        pal_has_alpha ? palette_plane.Row(is_gray ? 1 : 3) : nullptr;
    for (int i = 0; i < pal_w; i++) {
      uint8_t c0 = static_cast<uint8_t>(Clamp1<pixel_type>(p0[i], 0, 255));
      uint8_t c1 = static_cast<uint8_t>(Clamp1<pixel_type>(p1[i], 0, 255));
      uint8_t c2 = static_cast<uint8_t>(Clamp1<pixel_type>(p2[i], 0, 255));
      uint8_t ca =
          pa ? static_cast<uint8_t>(Clamp1<pixel_type>(pa[i], 0, 255)) : 255;
      if (out_nc == 1) {
        lut[i] = c0;
      } else if (out_nc == 2) {
        lut[i] = uint32_t{c0} | (uint32_t{ca} << 8);
      } else {
        lut[i] = uint32_t{c0} | (uint32_t{c1} << 8) | (uint32_t{c2} << 16) |
                 (uint32_t{ca} << 24);
      }
    }
    auto slow_pixel = [&](int idx, uint8_t* dst, pixel_type sep_a) {
      if (pal_nc == 1) idx = Clamp1<int>(idx, 0, pal_w - 1);
      auto getc = [&](size_t c) -> uint8_t {
        pixel_type v = palette_internal::GetPaletteValue(
            p_palette, idx, c, pal_w, pal_onerow, bit_depth);
        return static_cast<uint8_t>(Clamp1<pixel_type>(v, 0, 255));
      };
      uint8_t c0 = getc(0);
      uint8_t c1 = (!is_gray && pal_nc >= 3) ? getc(1) : c0;
      uint8_t c2 = (!is_gray && pal_nc >= 3) ? getc(2) : c0;
      uint8_t ca = pal_has_alpha
                       ? getc(is_gray ? 1 : 3)
                       : (sep_alpha ? static_cast<uint8_t>(
                                          Clamp1<pixel_type>(sep_a, 0, 255))
                                    : 255);
      if (out_nc == 1) {
        dst[0] = c0;
      } else if (out_nc == 2) {
        dst[0] = c0;
        dst[1] = ca;
      } else if (out_nc == 3) {
        dst[0] = c0;
        dst[1] = c1;
        dst[2] = c2;
      } else {
        dst[0] = c0;
        dst[1] = c1;
        dst[2] = c2;
        dst[3] = ca;
      }
    };

    for (size_t y = 0; y < ysize; y++) {
      const pixel_type* JXL_RESTRICT idx_row = gi.channel[0].Row(y);
      const pixel_type* JXL_RESTRICT a_row =
          sep_alpha ? gi.channel[1].Row(y) : nullptr;
      uint8_t* JXL_RESTRICT row_out = base_out + y * stride;
      if (out_nc == 3) {
        size_t x = 0;
        // Write 4 bytes per pixel for x + 1 < xsize (safe: overlaps next pixel).
        for (; x + 1 < xsize; x++) {
          int idx = idx_row[x];
          if (JXL_LIKELY(static_cast<uint32_t>(idx) <
                         static_cast<uint32_t>(pal_w))) {
            uint32_t px = lut[idx];
            StoreLE32(px, row_out + 3 * x);
          } else {
            slow_pixel(idx, row_out + 3 * x, 255);
          }
        }
        if (x < xsize) {
          int idx = idx_row[x];
          if (JXL_LIKELY(static_cast<uint32_t>(idx) <
                         static_cast<uint32_t>(pal_w))) {
            uint32_t px = lut[idx];
            row_out[3 * x + 0] = static_cast<uint8_t>(px);
            row_out[3 * x + 1] = static_cast<uint8_t>(px >> 8);
            row_out[3 * x + 2] = static_cast<uint8_t>(px >> 16);
          } else {
            slow_pixel(idx, row_out + 3 * x, 255);
          }
        }
      } else if (out_nc == 4 && !sep_alpha) {
        for (size_t x = 0; x < xsize; x++) {
          int idx = idx_row[x];
          if (JXL_LIKELY(static_cast<uint32_t>(idx) <
                         static_cast<uint32_t>(pal_w))) {
            uint32_t px = lut[idx];
            StoreLE32(px, row_out + 4 * x);
          } else {
            slow_pixel(idx, row_out + 4 * x, 255);
          }
        }
      } else {
        for (size_t x = 0; x < xsize; x++) {
          int idx = idx_row[x];
          pixel_type sa = a_row ? a_row[x] : 255;
          if (JXL_LIKELY(static_cast<uint32_t>(idx) <
                         static_cast<uint32_t>(pal_w))) {
            uint32_t px = lut[idx];
            if (out_nc == 1) {
              row_out[x] = static_cast<uint8_t>(px);
            } else if (out_nc == 2) {
              row_out[2 * x + 0] = static_cast<uint8_t>(px);
              row_out[2 * x + 1] =
                  sep_alpha
                      ? static_cast<uint8_t>(Clamp1<pixel_type>(sa, 0, 255))
                      : static_cast<uint8_t>(px >> 8);
            } else {
              row_out[4 * x + 0] = static_cast<uint8_t>(px);
              row_out[4 * x + 1] = static_cast<uint8_t>(px >> 8);
              row_out[4 * x + 2] = static_cast<uint8_t>(px >> 16);
              row_out[4 * x + 3] =
                  static_cast<uint8_t>(Clamp1<pixel_type>(sa, 0, 255));
            }
          } else {
            slow_pixel(idx, row_out + out_nc * x, sa);
          }
        }
      }
    }
  } else {
    auto cvt16 = [&](pixel_type v) -> uint16_t {
      uint16_t u = static_cast<uint16_t>(Clamp1<pixel_type>(v, 0, 65535));
      return swap_endian ? JXL_BSWAP16(u) : u;
    };
    for (size_t y = 0; y < ysize; y++) {
      const pixel_type* JXL_RESTRICT idx_row = gi.channel[0].Row(y);
      const pixel_type* JXL_RESTRICT a_row =
          sep_alpha ? gi.channel[1].Row(y) : nullptr;
      uint16_t* JXL_RESTRICT row_out =
          reinterpret_cast<uint16_t*>(base_out + y * stride);
      for (size_t x = 0; x < xsize; x++) {
        int idx = idx_row[x];
        if (pal_nc == 1) idx = Clamp1<int>(idx, 0, pal_w - 1);
        auto get16 = [&](size_t c) -> uint16_t {
          pixel_type v =
              JXL_LIKELY(static_cast<uint32_t>(idx) <
                         static_cast<uint32_t>(pal_w))
                  ? p_palette[c * pal_onerow + idx]
                  : palette_internal::GetPaletteValue(p_palette, idx, c, pal_w,
                                                      pal_onerow, bit_depth);
          return cvt16(v);
        };
        uint16_t c0 = get16(0);
        uint16_t c1 = (!is_gray && pal_nc >= 3) ? get16(1) : c0;
        uint16_t c2 = (!is_gray && pal_nc >= 3) ? get16(2) : c0;
        uint16_t ca = pal_has_alpha ? get16(is_gray ? 1 : 3)
                                    : (sep_alpha ? cvt16(a_row[x]) : 65535);
        if (out_nc == 1) {
          row_out[x] = c0;
        } else if (out_nc == 2) {
          row_out[2 * x + 0] = c0;
          row_out[2 * x + 1] = ca;
        } else if (out_nc == 3) {
          row_out[3 * x + 0] = c0;
          row_out[3 * x + 1] = c1;
          row_out[3 * x + 2] = c2;
        } else {
          row_out[4 * x + 0] = c0;
          row_out[4 * x + 1] = c1;
          row_out[4 * x + 2] = c2;
          row_out[4 * x + 3] = ca;
        }
      }
    }
  }
  return true;
}

}  // namespace

bool ModularFrameDecoder::CanDirectGroupOutput(
    const FrameHeader& frame_header,
    const PassesDecoderState* dec_state) const {
  if (!dec_state || !dec_state->direct_modular_int_output) return false;
  if (use_full_image || !do_color || !all_same_shift) return false;
  if (frame_header.encoding != FrameEncoding::kModular) return false;
  if (global_transform.size() > 1) return false;
  for (size_t c = full_image.nb_meta_channels; c < full_image.channel.size();
       c++) {
    const Channel& fc = full_image.channel[c];
    if (fc.hshift != 0 || fc.vshift != 0) return false;
  }
  return true;
}

void ModularFrameDecoder::MaybeDropFullImage() {
  if (full_image.transform.empty() && !have_something && all_same_shift) {
    use_full_image = false;
    JXL_DEBUG_V(6, "Dropping full image");
    for (auto& ch : full_image.channel) {
      // keep metadata on channels around, but dealloc their planes
      ch.plane = Plane<pixel_type>();
    }
  }
}

Status ModularFrameDecoder::DecodeGroup(
    const FrameHeader& frame_header, const Rect& rect, BitReader* reader,
    int minShift, int maxShift, const ModularStreamId& stream, bool zerofill,
    PassesDecoderState* dec_state, RenderPipelineInput* render_pipeline_input,
    bool allow_truncated, bool* should_run_pipeline, size_t thread_id,
    bool* did_direct_output) {
  JXL_DEBUG_V(6, "Decoding %s with rect %s and shift bracket %d..%d %s",
              stream.DebugString().c_str(), Description(rect).c_str(), minShift,
              maxShift, zerofill ? "using zerofill" : "");
  JXL_ENSURE(stream.kind == ModularStreamId::Kind::ModularDC ||
             stream.kind == ModularStreamId::Kind::ModularAC);
  const size_t xsize = rect.xsize();
  const size_t ysize = rect.ysize();
  JXL_ASSIGN_OR_RETURN(Image gi, Image::Create(memory_manager_, xsize, ysize,
                                               full_image.bitdepth, 0));
  gi.channel.reserve(full_image.channel.size());
  // start at the first bigger-than-groupsize non-metachannel
  size_t c = full_image.nb_meta_channels;
  for (; c < full_image.channel.size(); c++) {
    Channel& fc = full_image.channel[c];
    if (fc.w > frame_dim.group_dim || fc.h > frame_dim.group_dim) break;
  }
  size_t beginc = c;
  const bool can_use_scratch =
      !use_full_image && thread_id < group_scratch_.size();
  size_t scratch_idx = 0;
  for (; c < full_image.channel.size(); c++) {
    Channel& fc = full_image.channel[c];
    int shift = std::min(fc.hshift, fc.vshift);
    if (shift > maxShift) continue;
    if (shift < minShift) continue;
    Rect r(rect.x0() >> fc.hshift, rect.y0() >> fc.vshift,
           rect.xsize() >> fc.hshift, rect.ysize() >> fc.vshift, fc.w, fc.h);
    if (r.xsize() == 0 || r.ysize() == 0) continue;
    if (zerofill && use_full_image) {
      for (size_t y = 0; y < r.ysize(); ++y) {
        pixel_type* const JXL_RESTRICT row_out = r.Row(&fc.plane, y);
        memset(row_out, 0, r.xsize() * sizeof(*row_out));
      }
    } else {
      if (can_use_scratch && r.xsize() <= frame_dim.group_dim &&
          r.ysize() <= frame_dim.group_dim) {
        auto& pool_planes = group_scratch_[thread_id].planes;
        if (scratch_idx < pool_planes.size() &&
            pool_planes[scratch_idx].xsize() == frame_dim.group_dim &&
            pool_planes[scratch_idx].ysize() == frame_dim.group_dim) {
          Channel gc = Channel::CreateEmpty(memory_manager_, r.xsize(),
                                            r.ysize(), fc.hshift, fc.vshift);
          gc.plane = std::move(pool_planes[scratch_idx]);
          if (zerofill) {
            for (size_t y = 0; y < r.ysize(); ++y) {
              memset(gc.Row(y), 0, r.xsize() * sizeof(pixel_type));
            }
          }
          gi.channel.emplace_back(std::move(gc));
          scratch_idx++;
          continue;
        }
        if (r.xsize() == frame_dim.group_dim &&
            r.ysize() == frame_dim.group_dim) {
          // Allocate a full group_dim x group_dim scratch plane so both
          // interior and subsequent edge groups reuse it on this thread.
          Channel gc = Channel::CreateEmpty(memory_manager_, r.xsize(),
                                            r.ysize(), fc.hshift, fc.vshift);
          JXL_ASSIGN_OR_RETURN(
              gc.plane, Plane<pixel_type>::Create(memory_manager_,
                                                  frame_dim.group_dim,
                                                  frame_dim.group_dim));
          if (zerofill) ZeroFillImage(&gc.plane);
          gi.channel.emplace_back(std::move(gc));
          scratch_idx++;
          continue;
        }
      }
      JXL_ASSIGN_OR_RETURN(
          Channel gc, Channel::Create(memory_manager_, r.xsize(), r.ysize()));
      if (zerofill) ZeroFillImage(&gc.plane);
      gc.hshift = fc.hshift;
      gc.vshift = fc.vshift;
      gi.channel.emplace_back(std::move(gc));
    }
  }
  if (zerofill && use_full_image) return true;
  // Return full-size planes back to thread scratch pool on exit.
  auto return_scratch = MakeScopeGuard([&]() {
    if (!can_use_scratch) return;
    auto& pool_planes = group_scratch_[thread_id].planes;
    size_t slot = 0;
    for (auto& ch : gi.channel) {
      if (ch.plane.xsize() == frame_dim.group_dim &&
          ch.plane.ysize() == frame_dim.group_dim) {
        if (slot >= pool_planes.size()) {
          pool_planes.resize(slot + 1);
        }
        pool_planes[slot] = std::move(ch.plane);
        slot++;
      }
    }
  });
  // Return early if there's nothing to decode. Otherwise there might be
  // problems later (in ModularImageToDecodedRect).
  if (gi.channel.empty()) {
    if (dec_state && should_run_pipeline) {
      const auto* metadata = frame_header.nonserialized_metadata;
      if (do_color || metadata->m.num_extra_channels > 0) {
        // Signal to FrameDecoder that we do not have some of the required input
        // for the render pipeline.
        *should_run_pipeline = false;
      }
    }
    JXL_DEBUG_V(6, "Nothing to decode, returning early.");
    return true;
  }
  ModularOptions options;
  if (!zerofill) {
    auto status = ModularGenericDecompress(
        reader, gi, /*header=*/nullptr, stream.ID(frame_dim), &options,
        /*undo_transforms=*/true, &tree, &code, &context_map, allow_truncated);
    if (!allow_truncated) JXL_RETURN_IF_ERROR(status);
    if (status.IsFatalError()) return status;
  }
  // Undo global transforms that have been pushed to the group level
  if (!use_full_image) {
    const Rect dst_rect = rect.Crop(Rect(0, 0, frame_dim.xsize, frame_dim.ysize));
    const bool use_direct = (did_direct_output != nullptr) &&
                            CanDirectGroupOutput(frame_header, dec_state);
    if (use_direct) {
      const auto* metadata = frame_header.nonserialized_metadata;
      const bool is_gray = metadata->m.color_encoding.IsGray();
      const bool has_alpha = metadata->m.HasAlpha();
      const ImageOutput& out = dec_state->main_output;
      const size_t out_nc = out.format.num_channels;
      const bool is_u8 = (out.format.data_type == JXL_TYPE_UINT8);
      const bool swap_endian = SwapEndianness(out.format.endianness);
      // Fast fused YCoCg -> output buffer (most common fast-lossless RGB/RGBA).
      if (global_transform.size() == 1 &&
          global_transform[0].id == TransformId::kRCT &&
          global_transform[0].begin_c == 0 &&
          global_transform[0].rct_type == 6 && !is_gray &&
          gi.channel.size() >= 3) {
        const size_t gx = std::min(dst_rect.xsize(), gi.channel[0].w);
        const size_t gy = std::min(dst_rect.ysize(), gi.channel[0].h);
        const bool use_alpha =
            has_alpha && out_nc == 4 && gi.channel.size() >= 4;
        const size_t elem_size = is_u8 ? 1u : 2u;
        uint8_t* const base_out =
            reinterpret_cast<uint8_t*>(out.buffer) +
            dst_rect.y0() * out.stride + dst_rect.x0() * out_nc * elem_size;
        for (size_t y = 0; y < gy; y++) {
          const pixel_type* y_row = gi.channel[0].Row(y);
          const pixel_type* co_row = gi.channel[1].Row(y);
          const pixel_type* cg_row = gi.channel[2].Row(y);
          const pixel_type* a_row = use_alpha ? gi.channel[3].Row(y) : nullptr;
          if (is_u8) {
            HWY_DYNAMIC_DISPATCH(FusedInvYCoCgRowU8)
            (gx, y_row, co_row, cg_row, a_row, out_nc,
             base_out + y * out.stride);
          } else {
            HWY_DYNAMIC_DISPATCH(FusedInvYCoCgRowU16)
            (gx, y_row, co_row, cg_row, a_row, out_nc, swap_endian,
             reinterpret_cast<uint16_t*>(base_out + y * out.stride));
          }
        }
        *did_direct_output = true;
        return true;
      }
      // Fast group-level no-delta Palette -> output buffer.
      if (global_transform.size() == 1 &&
          global_transform[0].id == TransformId::kPalette &&
          global_palette_.xsize() > 0 && gi.channel.size() >= 1) {
        const uint32_t color_nc = is_gray ? 1u : 3u;
        if (global_palette_num_c_ == color_nc ||
            (has_alpha && global_palette_num_c_ == color_nc + 1u)) {
          JXL_RETURN_IF_ERROR(DirectPaletteToOutput(
              frame_header, gi, global_palette_, global_palette_num_c_,
              dst_rect, dec_state));
          *did_direct_output = true;
          return true;
        }
        JXL_RETURN_IF_ERROR(ApplyGroupPalette(gi, global_palette_,
                                              global_palette_num_c_,
                                              memory_manager_));
        JXL_RETURN_IF_ERROR(
            DirectImageToOutput(frame_header, gi, dst_rect, dec_state, nullptr));
        *did_direct_output = true;
        return true;
      }
      // Empty transform or other RCT type.
      for (const auto& t : global_transform) {
        JXL_RETURN_IF_ERROR(t.Inverse(gi, global_header.wp_header));
      }
      JXL_RETURN_IF_ERROR(
          DirectImageToOutput(frame_header, gi, dst_rect, dec_state, nullptr));
      *did_direct_output = true;
      return true;
    }

    JXL_ENSURE(render_pipeline_input);
    for (const auto& t : global_transform) {
      if (t.id == TransformId::kPalette && global_palette_.xsize() > 0) {
        JXL_RETURN_IF_ERROR(ApplyGroupPalette(gi, global_palette_,
                                              global_palette_num_c_,
                                              memory_manager_));
      } else {
        JXL_RETURN_IF_ERROR(t.Inverse(gi, global_header.wp_header));
      }
    }
    JXL_RETURN_IF_ERROR(ModularImageToDecodedRect(
        frame_header, gi, dec_state, nullptr, *render_pipeline_input,
        Rect(0, 0, gi.w, gi.h)));
    return true;
  }
  int gic = 0;
  for (c = beginc; c < full_image.channel.size(); c++) {
    Channel& fc = full_image.channel[c];
    int shift = std::min(fc.hshift, fc.vshift);
    if (shift > maxShift) continue;
    if (shift < minShift) continue;
    Rect r(rect.x0() >> fc.hshift, rect.y0() >> fc.vshift,
           rect.xsize() >> fc.hshift, rect.ysize() >> fc.vshift, fc.w, fc.h);
    if (r.xsize() == 0 || r.ysize() == 0) continue;
    JXL_ENSURE(use_full_image);
    JXL_RETURN_IF_ERROR(
        CopyImageTo(/*rect_from=*/Rect(0, 0, r.xsize(), r.ysize()),
                    /*from=*/gi.channel[gic].plane,
                    /*rect_to=*/r, /*to=*/&fc.plane));
    gic++;
  }
  return true;
}

Status ModularFrameDecoder::DecodeVarDCTDC(const FrameHeader& frame_header,
                                           size_t group_id, BitReader* reader,
                                           PassesDecoderState* dec_state) {
  JxlMemoryManager* memory_manager = dec_state->memory_manager();
  const Rect r = dec_state->shared->frame_dim.DCGroupRect(group_id);
  JXL_DEBUG_V(6, "Decoding VarDCT DC with rect %s", Description(r).c_str());
  // TODO(eustas): investigate if we could reduce the impact of
  //               EvalRationalPolynomial; generally speaking, the limit is
  //               2**(128/(3*magic)), where 128 comes from IEEE 754 exponent,
  //               3 comes from XybToRgb that cubes the values, and "magic" is
  //               the sum of all other contributions. 2**18 is known to lead
  //               to NaN on input found by fuzzing (see commit message).
  JXL_ASSIGN_OR_RETURN(Image image,
                       Image::Create(memory_manager, r.xsize(), r.ysize(),
                                     full_image.bitdepth, 3));
  size_t stream_id = ModularStreamId::VarDCTDC(group_id).ID(frame_dim);
  reader->Refill();
  size_t extra_precision = reader->ReadFixedBits<2>();
  float mul = 1.0f / (1 << extra_precision);
  ModularOptions options;
  for (size_t c = 0; c < 3; c++) {
    Channel& ch = image.channel[c < 2 ? c ^ 1 : c];
    ch.w >>= frame_header.chroma_subsampling.HShift(c);
    ch.h >>= frame_header.chroma_subsampling.VShift(c);
    JXL_RETURN_IF_ERROR(ch.shrink());
  }
  if (!ModularGenericDecompress(
          reader, image, /*header=*/nullptr, stream_id, &options,
          /*undo_transforms=*/true, &tree, &code, &context_map)) {
    return JXL_FAILURE("Failed to decode VarDCT DC group (DC group id %d)",
                       static_cast<int>(group_id));
  }
  DequantDC(r, &dec_state->shared_storage.dc_storage,
            &dec_state->shared_storage.quant_dc, image,
            dec_state->shared->quantizer.MulDC(), mul,
            dec_state->shared->cmap.base().DCFactors(),
            frame_header.chroma_subsampling, dec_state->shared->block_ctx_map);
  return true;
}

Status ModularFrameDecoder::DecodeAcMetadata(const FrameHeader& frame_header,
                                             size_t group_id, BitReader* reader,
                                             PassesDecoderState* dec_state) {
  JxlMemoryManager* memory_manager = dec_state->memory_manager();
  const Rect r = dec_state->shared->frame_dim.DCGroupRect(group_id);
  JXL_DEBUG_V(6, "Decoding AcMetadata with rect %s", Description(r).c_str());
  size_t upper_bound = r.xsize() * r.ysize();
  reader->Refill();
  size_t count = reader->ReadBits(CeilLog2Nonzero(upper_bound)) + 1;
  size_t stream_id = ModularStreamId::ACMetadata(group_id).ID(frame_dim);
  // YToX, YToB, ACS + QF, EPF
  JXL_ASSIGN_OR_RETURN(Image image,
                       Image::Create(memory_manager, r.xsize(), r.ysize(),
                                     full_image.bitdepth, 4));
  static_assert(kColorTileDimInBlocks == 8, "Color tile size changed");
  Rect cr(r.x0() >> 3, r.y0() >> 3, (r.xsize() + 7) >> 3, (r.ysize() + 7) >> 3);
  JXL_ASSIGN_OR_RETURN(
      image.channel[0],
      Channel::Create(memory_manager, cr.xsize(), cr.ysize(), 3, 3));
  JXL_ASSIGN_OR_RETURN(
      image.channel[1],
      Channel::Create(memory_manager, cr.xsize(), cr.ysize(), 3, 3));
  JXL_ASSIGN_OR_RETURN(image.channel[2],
                       Channel::Create(memory_manager, count, 2, 0, 0));
  ModularOptions options;
  if (!ModularGenericDecompress(
          reader, image, /*header=*/nullptr, stream_id, &options,
          /*undo_transforms=*/true, &tree, &code, &context_map)) {
    return JXL_FAILURE("Failed to decode AC metadata");
  }
  JXL_RETURN_IF_ERROR(
      ConvertPlaneAndClamp(Rect(image.channel[0].plane), image.channel[0].plane,
                           cr, &dec_state->shared_storage.cmap.ytox_map));
  JXL_RETURN_IF_ERROR(
      ConvertPlaneAndClamp(Rect(image.channel[1].plane), image.channel[1].plane,
                           cr, &dec_state->shared_storage.cmap.ytob_map));
  size_t num = 0;
  bool is444 = frame_header.chroma_subsampling.Is444();
  auto& ac_strategy = dec_state->shared_storage.ac_strategy;
  size_t xlim = std::min(ac_strategy.xsize(), r.x0() + r.xsize());
  size_t ylim = std::min(ac_strategy.ysize(), r.y0() + r.ysize());
  uint32_t local_used_acs = 0;
  for (size_t iy = 0; iy < r.ysize(); iy++) {
    size_t y = r.y0() + iy;
    int32_t* row_qf = r.Row(&dec_state->shared_storage.raw_quant_field, iy);
    uint8_t* row_epf = r.Row(&dec_state->shared_storage.epf_sharpness, iy);
    int32_t* row_in_1 = image.channel[2].plane.Row(0);
    int32_t* row_in_2 = image.channel[2].plane.Row(1);
    int32_t* row_in_3 = image.channel[3].plane.Row(iy);
    for (size_t ix = 0; ix < r.xsize(); ix++) {
      size_t x = r.x0() + ix;
      int sharpness = row_in_3[ix];
      if (sharpness < 0 || sharpness >= LoopFilter::kEpfSharpEntries) {
        return JXL_FAILURE("Corrupted sharpness field");
      }
      row_epf[ix] = sharpness;
      if (ac_strategy.IsValid(x, y)) {
        continue;
      }

      if (num >= count) return JXL_FAILURE("Corrupted stream");

      if (!AcStrategy::IsRawStrategyValid(row_in_1[num])) {
        return JXL_FAILURE("Invalid AC strategy");
      }
      local_used_acs |= 1u << row_in_1[num];
      AcStrategy acs = AcStrategy::FromRawStrategy(row_in_1[num]);
      if ((acs.covered_blocks_x() > 1 || acs.covered_blocks_y() > 1) &&
          !is444) {
        return JXL_FAILURE(
            "AC strategy not compatible with chroma subsampling");
      }
      // Ensure that blocks do not overflow *AC* groups.
      size_t next_x_ac_block = (x / kGroupDimInBlocks + 1) * kGroupDimInBlocks;
      size_t next_y_ac_block = (y / kGroupDimInBlocks + 1) * kGroupDimInBlocks;
      size_t next_x_dct_block = x + acs.covered_blocks_x();
      size_t next_y_dct_block = y + acs.covered_blocks_y();
      if (next_x_dct_block > next_x_ac_block || next_x_dct_block > xlim) {
        return JXL_FAILURE("Invalid AC strategy, x overflow");
      }
      if (next_y_dct_block > next_y_ac_block || next_y_dct_block > ylim) {
        return JXL_FAILURE("Invalid AC strategy, y overflow");
      }
      JXL_RETURN_IF_ERROR(
          ac_strategy.SetNoBoundsCheck(x, y, AcStrategyType(row_in_1[num])));
      row_qf[ix] = 1 + std::max<int32_t>(0, std::min(Quantizer::kQuantMax - 1,
                                                     row_in_2[num]));
      num++;
    }
  }
  dec_state->used_acs |= local_used_acs;
  if (frame_header.loop_filter.epf_iters > 0) {
    JXL_RETURN_IF_ERROR(ComputeSigma(frame_header.loop_filter, r, dec_state));
  }
  return true;
}

Status ModularFrameDecoder::ModularImageToDecodedRect(
    const FrameHeader& frame_header, Image& gi, PassesDecoderState* dec_state,
    jxl::ThreadPool* pool, RenderPipelineInput& render_pipeline_input,
    Rect modular_rect) const {
  const auto* metadata = frame_header.nonserialized_metadata;
  JXL_ENSURE(gi.transform.empty());

  auto get_row = [&](size_t c, size_t y) {
    const auto& buffer = render_pipeline_input.GetBuffer(c);
    return buffer.second.Row(buffer.first, y);
  };

  size_t c = 0;
  if (do_color) {
    const bool rgb_from_gray =
        metadata->m.color_encoding.IsGray() &&
        frame_header.color_transform == ColorTransform::kNone;
    const bool fp = metadata->m.bit_depth.floating_point_sample &&
                    frame_header.color_transform != ColorTransform::kXYB;
    for (; c < 3; c++) {
      double factor = full_image.bitdepth < 32
                          ? 1.0 / ((1u << full_image.bitdepth) - 1)
                          : 0;
      size_t c_in = c;
      if (frame_header.color_transform == ColorTransform::kXYB) {
        factor = dec_state->shared->matrices.DCQuants()[c];
        // XYB is encoded as YX(B-Y)
        if (c < 2) c_in = 1 - c;
      } else if (rgb_from_gray) {
        c_in = 0;
      }
      JXL_ENSURE(c_in < gi.channel.size());
      Channel& ch_in = gi.channel[c_in];
      // TODO(eustas): could we detect it on earlier stage?
      if (ch_in.w == 0 || ch_in.h == 0) {
        return JXL_FAILURE("Empty image");
      }
      JXL_ENSURE(ch_in.hshift <= 3 && ch_in.vshift <= 3);
      Rect r = render_pipeline_input.GetBuffer(c).second;
      Rect mr(modular_rect.x0() >> ch_in.hshift,
              modular_rect.y0() >> ch_in.vshift,
              DivCeil(modular_rect.xsize(), 1 << ch_in.hshift),
              DivCeil(modular_rect.ysize(), 1 << ch_in.vshift));
      mr = mr.Crop(Rect(0, 0, ch_in.w, ch_in.h));
      size_t xsize_shifted = r.xsize();
      size_t ysize_shifted = r.ysize();
      if (r.ysize() != mr.ysize() || r.xsize() != mr.xsize()) {
        return JXL_FAILURE("Dimension mismatch: trying to fit a %" PRIuS
                           "x%" PRIuS
                           " modular channel into "
                           "a %" PRIuS "x%" PRIuS " rect",
                           mr.xsize(), mr.ysize(), r.xsize(), r.ysize());
      }
      if (frame_header.color_transform == ColorTransform::kXYB && c == 2) {
        JXL_ENSURE(!fp);
        const auto process_row = [&](const uint32_t task,
                                     size_t /* thread */) -> Status {
          const size_t y = task;
          const pixel_type* const JXL_RESTRICT row_in = mr.Row(&ch_in.plane, y);
          const pixel_type* const JXL_RESTRICT row_in_Y =
              mr.Row(&gi.channel[0].plane, y);
          float* const JXL_RESTRICT row_out = get_row(c, y);
          HWY_DYNAMIC_DISPATCH(MultiplySum)
          (xsize_shifted, row_in, row_in_Y, factor, row_out);
          return true;
        };
        JXL_RETURN_IF_ERROR(RunOnPool(pool, 0, ysize_shifted,
                                      ThreadPool::NoInit, process_row,
                                      "ModularIntToFloat"));
      } else if (fp) {
        int bits = metadata->m.bit_depth.bits_per_sample;
        int exp_bits = metadata->m.bit_depth.exponent_bits_per_sample;
        const auto process_row = [&](const uint32_t task,
                                     size_t /* thread */) -> Status {
          const size_t y = task;
          const pixel_type* const JXL_RESTRICT row_in = mr.Row(&ch_in.plane, y);
          if (rgb_from_gray) {
            for (size_t cc = 0; cc < 3; cc++) {
              float* const JXL_RESTRICT row_out = get_row(cc, y);
              JXL_RETURN_IF_ERROR(
                  int_to_float(row_in, row_out, xsize_shifted, bits, exp_bits));
            }
          } else {
            float* const JXL_RESTRICT row_out = get_row(c, y);
            JXL_RETURN_IF_ERROR(
                int_to_float(row_in, row_out, xsize_shifted, bits, exp_bits));
          }
          return true;
        };
        JXL_RETURN_IF_ERROR(RunOnPool(pool, 0, ysize_shifted,
                                      ThreadPool::NoInit, process_row,
                                      "ModularIntToFloat_losslessfloat"));
      } else {
        const auto process_row = [&](const uint32_t task,
                                     size_t /* thread */) -> Status {
          const size_t y = task;
          const pixel_type* const JXL_RESTRICT row_in = mr.Row(&ch_in.plane, y);
          if (rgb_from_gray) {
            if (full_image.bitdepth < 23) {
              HWY_DYNAMIC_DISPATCH(RgbFromSingle)
              (xsize_shifted, row_in, factor, get_row(0, y), get_row(1, y),
               get_row(2, y));
            } else {
              SingleFromSingleAccurate(xsize_shifted, row_in, factor,
                                       get_row(0, y));
              SingleFromSingleAccurate(xsize_shifted, row_in, factor,
                                       get_row(1, y));
              SingleFromSingleAccurate(xsize_shifted, row_in, factor,
                                       get_row(2, y));
            }
          } else {
            float* const JXL_RESTRICT row_out = get_row(c, y);
            if (full_image.bitdepth < 23) {
              HWY_DYNAMIC_DISPATCH(SingleFromSingle)
              (xsize_shifted, row_in, factor, row_out);
            } else {
              SingleFromSingleAccurate(xsize_shifted, row_in, factor, row_out);
            }
          }
          return true;
        };
        JXL_RETURN_IF_ERROR(RunOnPool(pool, 0, ysize_shifted,
                                      ThreadPool::NoInit, process_row,
                                      "ModularIntToFloat"));
      }
      if (rgb_from_gray) {
        break;
      }
    }
    if (rgb_from_gray) {
      c = 1;
    }
  }
  size_t num_extra_channels = metadata->m.num_extra_channels;
  for (size_t ec = 0; ec < num_extra_channels; ec++, c++) {
    const ExtraChannelInfo& eci = metadata->m.extra_channel_info[ec];
    int bits = eci.bit_depth.bits_per_sample;
    int exp_bits = eci.bit_depth.exponent_bits_per_sample;
    bool fp = eci.bit_depth.floating_point_sample;
    JXL_ENSURE(fp || bits < 32);
    const double factor = fp ? 0 : (1.0 / ((1u << bits) - 1));
    JXL_ENSURE(c < gi.channel.size());
    Channel& ch_in = gi.channel[c];
    const auto& buffer = render_pipeline_input.GetBuffer(3 + ec);
    Rect r = buffer.second;
    Rect mr(modular_rect.x0() >> ch_in.hshift,
            modular_rect.y0() >> ch_in.vshift,
            DivCeil(modular_rect.xsize(), 1 << ch_in.hshift),
            DivCeil(modular_rect.ysize(), 1 << ch_in.vshift));
    mr = mr.Crop(Rect(0, 0, ch_in.w, ch_in.h));
    if (r.ysize() != mr.ysize() || r.xsize() != mr.xsize()) {
      return JXL_FAILURE("Dimension mismatch: trying to fit a %" PRIuS
                         "x%" PRIuS
                         " modular channel into "
                         "a %" PRIuS "x%" PRIuS " rect",
                         mr.xsize(), mr.ysize(), r.xsize(), r.ysize());
    }
    for (size_t y = 0; y < r.ysize(); ++y) {
      float* const JXL_RESTRICT row_out = r.Row(buffer.first, y);
      const pixel_type* const JXL_RESTRICT row_in = mr.Row(&ch_in.plane, y);
      if (fp) {
        JXL_RETURN_IF_ERROR(
            int_to_float(row_in, row_out, r.xsize(), bits, exp_bits));
      } else {
        if (full_image.bitdepth < 23) {
          HWY_DYNAMIC_DISPATCH(SingleFromSingle)
          (r.xsize(), row_in, factor, row_out);
        } else {
          SingleFromSingleAccurate(r.xsize(), row_in, factor, row_out);
        }
      }
    }
  }
  return true;
}

Status ModularFrameDecoder::FinalizeDecoding(const FrameHeader& frame_header,
                                             PassesDecoderState* dec_state,
                                             jxl::ThreadPool* pool,
                                             bool inplace) {
  if (!use_full_image) return true;
  JxlMemoryManager* memory_manager = dec_state->memory_manager();
  Image gi{memory_manager};
  if (inplace) {
    gi = std::move(full_image);
  } else {
    JXL_ASSIGN_OR_RETURN(gi, Image::Clone(full_image));
  }
  size_t xsize = gi.w;
  size_t ysize = gi.h;

  JXL_DEBUG_V(3, "Finalizing decoding for modular image: %s",
              gi.DebugString().c_str());

  // Don't use threads if total image size is smaller than a group
  if (xsize * ysize < frame_dim.group_dim * frame_dim.group_dim) pool = nullptr;

  // Undo the global transforms
  gi.undo_transforms(global_header.wp_header, pool);
  JXL_ENSURE(global_transform.empty());
  if (gi.error) return JXL_FAILURE("Undoing transforms failed");

  if (dec_state->direct_modular_int_output && do_color) {
    const auto* metadata = frame_header.nonserialized_metadata;
    const size_t req_chans =
        (metadata->m.color_encoding.IsGray() ? 1 : 3) +
        (metadata->m.HasAlpha() ? 1 : 0);
    bool direct_ok = gi.channel.size() >= req_chans &&
                     gi.w == dec_state->width && gi.h == dec_state->height;
    for (size_t c = 0; c < req_chans && direct_ok; c++) {
      if (gi.channel[c].w != gi.w || gi.channel[c].h != gi.h ||
          gi.channel[c].hshift != 0 || gi.channel[c].vshift != 0) {
        direct_ok = false;
      }
    }
    if (direct_ok) {
      return DirectImageToOutput(frame_header, gi, Rect(0, 0, gi.w, gi.h),
                                 dec_state, pool);
    }
  }

  for (size_t i = 0; i < dec_state->shared->frame_dim.num_groups; i++) {
    dec_state->render_pipeline->ClearDone(i);
  }

  const auto init = [&](size_t num_threads) -> Status {
    bool use_group_ids = (frame_header.encoding == FrameEncoding::kVarDCT ||
                          (frame_header.flags & FrameHeader::kNoise));
    JXL_RETURN_IF_ERROR(dec_state->render_pipeline->PrepareForThreads(
        num_threads, use_group_ids));
    return true;
  };
  const auto process_group = [&](const uint32_t group,
                                 size_t thread_id) -> Status {
    RenderPipelineInput input =
        dec_state->render_pipeline->GetInputBuffers(group, thread_id);
    JXL_RETURN_IF_ERROR(ModularImageToDecodedRect(
        frame_header, gi, dec_state, nullptr, input,
        dec_state->shared->frame_dim.GroupRect(group)));
    JXL_RETURN_IF_ERROR(input.Done());
    return true;
  };
  JXL_RETURN_IF_ERROR(RunOnPool(pool, 0,
                                dec_state->shared->frame_dim.num_groups, init,
                                process_group, "ModularToRect"));
  return true;
}

static constexpr const float kAlmostZero = 1e-8f;

Status ModularFrameDecoder::DecodeQuantTable(
    JxlMemoryManager* memory_manager, size_t required_size_x,
    size_t required_size_y, BitReader* br, QuantEncoding* encoding, size_t idx,
    ModularFrameDecoder* modular_frame_decoder) {
  JXL_RETURN_IF_ERROR(F16Coder::Read(br, &encoding->qraw.qtable_den));
  if (encoding->qraw.qtable_den < kAlmostZero) {
    // qtable[] values are already checked for <= 0 so the denominator may not
    // be negative.
    return JXL_FAILURE("Invalid qtable_den: value too small");
  }
  JXL_ASSIGN_OR_RETURN(
      Image image,
      Image::Create(memory_manager, required_size_x, required_size_y, 8, 3));
  ModularOptions options;
  if (modular_frame_decoder) {
    JXL_ASSIGN_OR_RETURN(ModularStreamId qt, ModularStreamId::QuantTable(idx));
    JXL_RETURN_IF_ERROR(ModularGenericDecompress(
        br, image, /*header=*/nullptr, qt.ID(modular_frame_decoder->frame_dim),
        &options, /*undo_transforms=*/true, &modular_frame_decoder->tree,
        &modular_frame_decoder->code, &modular_frame_decoder->context_map));
  } else {
    JXL_RETURN_IF_ERROR(ModularGenericDecompress(br, image, /*header=*/nullptr,
                                                 0, &options,
                                                 /*undo_transforms=*/true));
  }
  if (!encoding->qraw.qtable) {
    encoding->qraw.qtable =
        new std::vector<int>(required_size_x * required_size_y * 3);
  } else {
    JXL_ENSURE(encoding->qraw.qtable->size() ==
               required_size_x * required_size_y * 3);
  }
  int* qtable = encoding->qraw.qtable->data();
  for (size_t c = 0; c < 3; c++) {
    for (size_t y = 0; y < required_size_y; y++) {
      int32_t* JXL_RESTRICT row = image.channel[c].Row(y);
      for (size_t x = 0; x < required_size_x; x++) {
        qtable[c * required_size_x * required_size_y + y * required_size_x +
               x] = row[x];
        if (row[x] <= 0) {
          return JXL_FAILURE("Invalid raw quantization table");
        }
      }
    }
  }
  return true;
}

}  // namespace jxl
#endif  // HWY_ONCE
