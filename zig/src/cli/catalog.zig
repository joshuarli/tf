//! The chat checkpoints the supported-models guide serves, with Hub sizes and the one-stream speeds our docs measured.
const std = @import("std");
const Backend = @import("sys").machine.Backend;

/// One stream's decode tok/s with drafts as shipped (or `plain`), on the chip it ran on, and the doc that records it.
pub const Speed = struct { backend: Backend, chip: []const u8, tok_s: f32, plain: bool = false, src: []const u8 };

/// TensorFold Web's quality suite on this checkpoint (tools/quality_suite.py): items passed of those graded.
pub const Quality = struct { passed: u16, items: u16, receipt: []const u8 };

/// The suite every quality figure here was measured with; a run under another digest is not comparable.
pub const quality_digest = "d21a62442423";

pub const Entry = struct {
    title: []const u8,
    format: []const u8,
    repo: []const u8,
    revision: ?[]const u8 = null,
    drafter: ?[]const u8 = null,
    drafter_revision: ?[]const u8 = null,
    /// Installed with `hf download` into ~/models/DIR as its recipe does, not with `tensorfold pull`.
    hf_dir: ?[]const u8 = null,
    /// Safetensors bytes on the Hub, drafter included.
    download: u64,
    /// What the engine keeps resident, where the model guide documents a figure other than the download.
    resident: ?u64 = null,
    metal: bool = false,
    cuda: bool = false,
    /// Machines its recipe needs; GLM-5.3-Flash is served by a pair.
    machines: u8 = 1,
    /// `drafts`: M1-M4 serve it without its drafter (M5 tensor units); `only`: M1-M4 untested.
    m5: enum { any, drafts, only } = .any,
    speeds: []const Speed = &.{},
    quality: ?Quality = null,
    recipe: []const u8,

    pub fn residentBytes(e: *const Entry) u64 {
        return e.resident orelse e.download;
    }
};

fn tenthsGib(t: u64) u64 {
    return t * (1 << 30) / 10;
}

pub const entries = [_]Entry{
    .{ .title = "Inkling 2 Mini", .format = "NVFP4 / MXFP8", .repo = "thinkingmachines/Inkling-2-Mini", .revision = "ed40e7da625f594fc9c4990f5f66be24873c22d7", .drafter = "incoai/Inkling-2-Mini-DFlash2", .download = 20_000_000_000, .resident = 17_000_000_000, .metal = true, .recipe = "docs/recipes/inkling-2-mini.md" },
};

test "catalog entries are pinned and served on Metal" {
    for (entries) |e| {
        try std.testing.expect(e.download > 0 and e.metal);
        try std.testing.expect(std.mem.indexOfScalar(u8, e.repo, '/') != null);
        try std.testing.expectEqual(@as(usize, 40), e.revision.?.len);
    }
}
