//! The Inkling-only Metal engines: the registry the CLI reads and the Inkling 2 Mini opener.
const std = @import("std");
const api = @import("engine_api");
const metal = @import("metal");
const Allocator = std.mem.Allocator;

pub const backends: []const []const u8 = &.{"metal"};
pub const serves: []const []const u8 = &.{ "--checkpoint-slots", "--spill-gib", "--mtp-drafts", "--mtp-confidence" };
pub const families: []const api.Family = &.{
    .{ .model_type = "inkling2_loop", .formats = &.{ "nvfp4", "mxfp8" } },
};

pub fn chip(a: Allocator) ?[]const u8 {
    const device = metal.Device.init() catch return null;
    defer device.deinit();
    var words = std.mem.tokenizeScalar(u8, std.mem.span(device.name()), ' ');
    if (!std.ascii.eqlIgnoreCase(words.next() orelse return null, "apple")) return null;
    const model = words.next() orelse return null;
    if (model.len < 2 or std.ascii.toLower(model[0]) != 'm') return null;
    const generation = std.fmt.parseInt(u32, model[1..], 10) catch return null;
    if (generation == 0) return null;
    return std.fmt.allocPrint(a, "apple-m{d}", .{generation}) catch null;
}

pub fn deviceName(a: Allocator, _: ?u32) ?[]const u8 {
    const device = metal.Device.init() catch return null;
    defer device.deinit();
    return a.dupe(u8, std.mem.span(device.name())) catch null;
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (!std.mem.eql(u8, o.model_type, "inkling2_loop")) {
        problem.* = try std.fmt.allocPrint(a, "this build serves Inkling 2 Mini only, not {s}", .{o.model_type});
        return null;
    }
    return @import("inkling2_loop.zig").open(a, gpa, io, o, problem);
}
