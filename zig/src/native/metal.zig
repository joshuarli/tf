//! The Inkling-only Metal engines: the registry the CLI reads and the Inkling 2 Mini opener.
const std = @import("std");
const api = @import("engine_api");
const Allocator = std.mem.Allocator;

pub const backends: []const []const u8 = &.{"metal"};
pub const serves: []const []const u8 = &.{ "--checkpoint-slots", "--spill-gib", "--mtp-drafts", "--mtp-confidence" };
pub const families: []const api.Family = &.{
    .{ .model_type = "inkling2_loop", .formats = &.{ "nvfp4", "mxfp8" } },
};

pub fn chip(a: Allocator) ?[]const u8 {
    _ = a;
    return null;
}

pub fn deviceName(a: Allocator, device: ?u32) ?[]const u8 {
    _ = a;
    _ = device;
    return null;
}

pub const Qwen27Budget = struct {
    slots: u32 = 0,
    streams: u32 = 0,
    total: u64 = 0,
    context: u32 = 0,
    rows: u32 = 0,
    working_set: u64 = 0,
};

pub const qwen27_margin: u64 = 0;

pub fn qwen27Budget(a: Allocator, io: std.Io, t: []const u8, dir: []const u8, weights: u64, context: ?i64, streams: u32, fixed: bool, problem: *[]const u8) !?Qwen27Budget {
    _ = a;
    _ = io;
    _ = t;
    _ = dir;
    _ = weights;
    _ = context;
    _ = streams;
    _ = fixed;
    _ = problem;
    return null;
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (!std.mem.eql(u8, o.model_type, "inkling2_loop")) {
        problem.* = try std.fmt.allocPrint(a, "this build serves Inkling 2 Mini only, not {s}", .{o.model_type});
        return null;
    }
    return @import("inkling2_loop.zig").open(a, gpa, io, o, problem);
}
