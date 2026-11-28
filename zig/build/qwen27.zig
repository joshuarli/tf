//! The Qwen3.8-27B half of the Metal build: the core modules its engine imports by name, its programs and tests.

const std = @import("std");

/// The core modules the engine imports by name for the 27B family, made once per engine module.
pub const Shared = struct {
    delta: *std.Build.Module,
    runtime_sources: *std.Build.Module,
    gdn_source: *std.Build.Module,
    bf16_topk: *std.Build.Module,
    bf16_topk_gpu: *std.Build.Module,
    tree_round: *std.Build.Module,
    tree_round_gpu: *std.Build.Module,
    tree_commit: *std.Build.Module,
    draft_ops: *std.Build.Module,
};

/// The 27B's Metal sources, embedded by name (zig/kernels/metal/qwen27).
const parts = [_][]const u8{ "xsum", "norm_xs", "norm_input", "mlp_xs", "mlp_ane", "glue", "copy", "moe", "moe_rows", "attention_mpp", "attention_io", "attention_prompt", "attention_prompt_sg" };

/// The shared modules, imported into `engine` (whose `core` is itself) for the server and the release binary.
pub fn engineModules(b: *std.Build, target: std.Build.ResolvedTarget, metal: *std.Build.Module, sources: *std.Build.Module, engine: *std.Build.Module) Shared {
    const files = b.addWriteFiles();
    var index: []const u8 = "";
    for (parts) |part| {
        _ = files.addCopyFile(b.path(b.fmt("zig/kernels/metal/qwen27/{s}.metal", .{part})), b.fmt("{s}.metal", .{part}));
        index = b.fmt("{s}pub const {s} = @embedFile(\"{s}.metal\");\n", .{ index, part, part });
    }
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/deltanet.metal"), "gdn.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/deltanet_slots.metal"), "gdn_slots.metal");
    const bf16_topk = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_topk.zig"), .target = target, .optimize = .ReleaseSafe });
    const tree_round = b.createModule(.{ .root_source_file = b.path("zig/src/core/tree_round.zig"), .target = target, .optimize = .ReleaseSafe });
    const s: Shared = .{
        .delta = b.createModule(.{ .root_source_file = b.path("zig/src/core/deltanet_kernels.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } }),
        .runtime_sources = b.createModule(.{ .root_source_file = files.add("qwen_runtime_sources.zig", index) }),
        .gdn_source = b.createModule(.{ .root_source_file = files.add("qwen_gdn_source.zig", "pub const text = @embedFile(\"gdn.metal\") ++ \"\\n\" ++ @embedFile(\"gdn_slots.metal\");\n") }),
        .bf16_topk = bf16_topk,
        .bf16_topk_gpu = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_topk_gpu.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "bf16_topk", .module = bf16_topk }, .{ .name = "bf16_topk_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/bf16_topk_sources.zig") }) } } }),
        .tree_round = tree_round,
        .tree_round_gpu = b.createModule(.{ .root_source_file = b.path("zig/src/core/tree_round_gpu.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tree_round", .module = tree_round }, .{ .name = "tree_round_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/tree_round_sources.zig") }) } } }),
        .tree_commit = b.createModule(.{ .root_source_file = b.path("zig/src/core/tree_commit_gpu.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tree_round", .module = tree_round }, .{ .name = "tree_commit_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/tree_commit_sources.zig") }) } } }),
        .draft_ops = b.createModule(.{ .root_source_file = b.path("zig/src/core/draft_ops.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "draft_ops_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/draft_ops_sources.zig") }) } } }),
    };
    engine.addImport("core", engine);
    engine.addImport("core_delta", s.delta);
    engine.addImport("qwen_runtime_sources", s.runtime_sources);
    engine.addImport("bf16_topk", s.bf16_topk);
    engine.addImport("bf16_topk_gpu", s.bf16_topk_gpu);
    engine.addImport("tree_round", s.tree_round);
    engine.addImport("tree_round_gpu", s.tree_round_gpu);
    engine.addImport("tree_commit_gpu", s.tree_commit);
    engine.addImport("draft_ops", s.draft_ops);
    return s;
}

/// A program that builds into zig-out/bin under its own step.
fn program(b: *std.Build, name: []const u8, about: []const u8, path: []const u8, target: std.Build.ResolvedTarget, strip: bool, imports: []const std.Build.Module.Import) *std.Build.Step.Compile {
    const exe = b.addExecutable(.{ .name = name, .root_module = b.createModule(.{ .root_source_file = b.path(path), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .strip = if (strip) true else null, .imports = imports }) });
    b.step(name, about).dependOn(&b.addInstallArtifact(exe, .{}).step);
    return exe;
}
