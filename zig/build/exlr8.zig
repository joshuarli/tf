//! The EXLR8 core as the checkpoint CLI imports it, from the engine module's own copy.
const std = @import("std");

pub fn coreAlias(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, core: *std.Build.Module) *std.Build.Module {
    var text: []const u8 = b.fmt("const e = @import(\"core\").exlr8;\n", .{});
    for ([_][]const u8{ "codec", "experts", "dense", "job", "manifest", "node", "pack", "release", "safetensors", "xxhash64" }) |name| text = b.fmt("{s}pub const {s} = e.{s};\n", .{ text, name, name });
    return b.createModule(.{ .root_source_file = b.addWriteFiles().add("exlr8_alias.zig", text), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} });
}
