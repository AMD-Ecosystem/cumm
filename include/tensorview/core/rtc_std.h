// SPDX-License-Identifier: Apache-2.0

// Standard library for runtime-compiled kernels. NVRTC has none, so
// nvrtc_std.h supplies the parts tensorview uses; hipRTC compiles against
// the host C++ standard library, so the real headers are used there.
#pragma once
#if defined(__HIPCC_RTC__)
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#else
#include "nvrtc_std.h"
#endif
