//! The server's shared JSON values and family-prompt shims, for the Inkling-only native server.
const std = @import("std");

pub fn json(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/server/json.zig"), .target = target, .optimize = optimize });
}

pub fn addTo(
    b: *std.Build,
    m: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    const j = json(b, target, optimize);
    m.addImport("json", j);
    m.addImport("dsv41_chat", b.createModule(.{
        .root_source_file = b.path("zig/src/families/deepseek_v41/serve/template.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "json", .module = j }},
    }));
    m.addImport("uocr_chat", b.createModule(.{ .root_source_file = b.path("zig/src/families/uocr/chat.zig"), .target = target, .optimize = optimize }));
    m.addImport("drama_prompt", b.createModule(.{ .root_source_file = b.path("zig/src/families/drama3/prompt.zig"), .target = target, .optimize = optimize }));
    if (m.import_table.get("engine_api")) |api| if (api.import_table.get("lanes")) |lanes| m.addImport("lanes", lanes);
    return j;
}
