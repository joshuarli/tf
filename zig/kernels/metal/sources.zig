//! Metal kernel sources the Inkling 2 Mini engine compiles at run time, embedded in the executable.

/// The 27B KV in pages of the core pool: the drafter shares this address translation.
pub const qwen27_paged = @import("qwen27/paged.zig");

/// The core KV pool's page address (core/metal_kv_pages.zig checks its page size).
pub const kv_pages = @embedFile("core/kv_pages.h");

/// The NAX helpers the prefill files include (`#include "../nax.h"`, inlined before compiling).
pub const nax = @embedFile("nax.h");

pub const core_row_projection = @embedFile("core/row_projection.metal");
pub const core_row_projection_legacy = @embedFile("core/row_projection_legacy.metal");
pub const core_binned_projection = @embedFile("core/binned_projection.metal");
pub const core_tile_qmm = @embedFile("core/tile_qmm.metal") ++ @embedFile("core/tile_qmv.metal") ++
    @embedFile("core/tile_qmv_rows.metal");
pub const core_exl3_projection = @embedFile("core/exl3_projection.metal");
pub const core_exlr8_projection = @embedFile("core/exlr8_projection.metal");
pub const core_exlr8_dense = @embedFile("core/exlr8_dense.metal");
pub const core_exlr8_prompt = @embedFile("core/exlr8_prompt.metal");
pub const core_exlr8_dense_prompt = @embedFile("core/exlr8_dense_prompt.metal");
pub const core_pair_rows = @embedFile("core/pair_rows.metal");

pub const core_grammar_mask = @embedFile("core/grammar_mask.metal");

/// Routed experts with an expert's member rows two or four at a time (each row's sums unchanged).
/// GLM's router shape is no longer served; only the core router remains.
pub const core_moe_route = @embedFile("core/moe_route.metal");
pub const core_affine_mm = @embedFile("core/affine_mm.metal") ++ @embedFile("core/affine_mm_glu.metal");
pub const core_affine_nonfinite = @embedFile("core/affine_mm_nonfinite.h");
pub const core_hc_boundary = @embedFile("core/hc_boundary.metal");

/// The core lane projection (tensor units): every window row's sums in one weight read, and its row order.
pub const core_lane_projection = @embedFile("core/lane_projection.metal");
pub const core_lane_order = @embedFile("core/lane_order.metal");
/// Lane rows attending a shared context through an explicit mask (core/shared_attention.zig).
pub const core_shared_attention = @embedFile("core/shared_attention.metal");
/// The core DeltaNet kernels (core/deltanet_kernels.zig).
pub const core_deltanet = @embedFile("core/deltanet.metal") ++ "\n" ++ @embedFile("core/deltanet_slots.metal");
/// 4-bit projections on simdgroup-matrix tiles before the M5 (core/simd_qmm.zig).
pub const core_simd_qmm = @embedFile("core/simd_qmm.metal");
/// 2- to 8-bit projections on the same tiles, rows written at a stride (core/simd_qmm_bits.zig).
pub const core_simd_qmm_bits = @embedFile("core/simd_qmm_bits.metal");

pub const core_weight_only_body = @embedFile("core/weight_only.h");
pub const core_weight_only = @embedFile("core/weight_only.metal");
pub const core_hc_activation_body = @embedFile("core/hc_activation.h");
pub const core_hc_activation = @embedFile("core/hc_activation.metal");
pub const core_hc_pointwise = @embedFile("core/hc_pointwise.metal");
