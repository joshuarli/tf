//! libtfgrammar, structured output's optional runtime library (tf_grammar.cc over xgrammar), built beside bin/.

const std = @import("std");

pub const pinned = @import("../src/platform/grammar_library.zig").pinned;
pub const clone = @import("../src/platform/grammar_library.zig").clone;
pub fn library(b: *std.Build, target: std.Build.ResolvedTarget, dir: []const u8) ?*std.Build.Step.Compile {
    var code: u8 = 0;
    const tag = b.runAllowFail(&.{ "git", "-C", dir, "describe", "--tags", "--exact-match" }, &code, .ignore) catch return null;
    if (!std.mem.eql(u8, std.mem.trim(u8, tag, "\r\n"), pinned)) return null;
    const root: std.Build.LazyPath = .{ .cwd_relative = dir };
    const mod = b.createModule(.{ .target = target, .optimize = .ReleaseFast, .link_libcpp = true, .strip = true });
    // xgrammar's checks keep __FILE__: the map keeps the checkout's absolute path out of the shipped library
    const map = b.fmt("-ffile-prefix-map={s}=xgrammar", .{dir});
    const flags = [_][]const u8{ "-std=c++17", "-DXGRAMMAR_ENABLE_CPPTRACE=0", "-fexceptions", "-Wno-everything", map };
    mod.addIncludePath(root.path(b, "include"));
    mod.addIncludePath(root.path(b, "3rdparty/picojson"));
    mod.addIncludePath(root.path(b, "3rdparty/dlpack/include"));
    mod.addIncludePath(root.path(b, "cpp"));
    mod.addCSourceFiles(.{ .root = root, .files = sources(b, dir), .flags = &flags });
    mod.addCSourceFile(.{ .file = b.path("zig/src/grammar/tf_grammar.cc"), .flags = &flags });
    mod.addCSourceFile(.{ .file = b.path("zig/src/grammar/tf_budget.cc"), .flags = &flags });
    return b.addLibrary(.{ .name = "tfgrammar", .linkage = .dynamic, .root_module = mod });
}
fn sources(b: *std.Build, dir: []const u8) []const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    const io = b.graph.io;
    var cpp = std.Io.Dir.cwd().openDir(io, b.pathJoin(&.{ dir, "cpp" }), .{ .iterate = true }) catch return &.{};
    defer cpp.close(io);
    var walk = cpp.walk(b.allocator) catch @panic("OOM");
    defer walk.deinit();
    while (walk.next(io) catch null) |e| {
        if (e.kind != .file or !std.mem.endsWith(u8, e.path, ".cc") or std.mem.startsWith(u8, e.path, "tvm_ffi")) continue;
        out.append(b.allocator, b.pathJoin(&.{ "cpp", e.path })) catch @panic("OOM");
    }
    std.mem.sort([]const u8, out.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    return out.items;
}
