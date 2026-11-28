//! The `info` command: one checkpoint's family, format, context, weights size and memory floor or startup budget.
const std = @import("std");
const Allocator = std.mem.Allocator;
const hub = @import("hub.zig");

pub const GiB: u64 = 1 << 30;

/// The same reserve the native residency and preflight bounds keep.
pub const runtime_margin = @import("sys").memory_policy.margin;

pub fn run(a: Allocator, io: std.Io, out: *std.Io.Writer, env: ?*const std.process.Environ.Map, override: ?[]const u8, model: []const u8) !u8 {
    const dir: []const u8 = blk: {
        if (hub.isDir(io, model)) break :blk model;
        if (hub.isRepoIdLike(model)) {
            const root = try hub.cacheDir(a, env, override);
            if (try hub.cachedSnapshot(a, io, root, model)) |snapshot| break :blk snapshot;
            try out.print("{s} is not in the Hugging Face cache; run: tensorfold pull {s}\n", .{ model, model });
            return 1;
        }
        try out.print("{s} is neither a directory nor a Hugging Face repo id (owner/name)\n", .{model});
        return 1;
    };
    var problem: []const u8 = "";
    const bytes = @import("checkpoint_config").read(a, io, dir, &problem) catch |e| {
        if (e == error.OutOfMemory) return e;
        try out.print("{s}: {s}\n", .{ model, problem });
        return 1;
    };
    if (bytes) |b| a.free(b);
    const model_type = hub.modelType(a, io, dir);
    const family = hub.family(model_type) orelse {
        try out.print("{s}: this build serves Inkling 2 Mini only; unsupported model_type {s}\n", .{ model, model_type });
        return 1;
    };
    const weights = try hub.sizeOf(a, io, dir);
    const details = hub.configDetails(a, io, dir);
    defer if (details.modelopt_formats) |formats| {
        for (formats) |format| a.free(format);
        a.free(formats);
    };
    try out.print("family: {s} ({s})\n", .{ family.title, family.model_type });
    if (hub.quantization(a, io, dir)) |q| {
        try out.print("format: {d}-bit, group {d}\n", .{ q.bits, q.group });
    } else if (details.modelopt_formats) |formats| {
        if (formats.len == 1) {
            try out.print("format: modelopt {s}\n", .{formats[0]});
        } else {
            try out.writeAll("format: modelopt mixed precision (");
            for (formats, 0..) |format, i| {
                if (i != 0) try out.writeAll(", ");
                try out.writeAll(format);
            }
            try out.writeAll(")\n");
        }
    } else {
        try out.print("format: full precision\n", .{});
    }
    if (hub.configInt(a, io, dir, "max_position_embeddings")) |context| {
        try out.print("context: {d}\n", .{context});
    }
    try out.print("weights: {d:.2} GiB ({d} bytes)\n", .{ @as(f64, @floatFromInt(weights)) / GiB, weights });
    try out.print("memory floor: {d:.2} GiB (weights plus a {d:.2} GiB runtime margin)\n", .{
        @as(f64, @floatFromInt(weights + runtime_margin)) / GiB,
        @as(f64, @floatFromInt(runtime_margin)) / GiB,
    });
    return 0;
}

test "info prints family, format, context, weights and floor for a cached checkpoint" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    const root = try std.fmt.allocPrint(a, ".tf-info-test-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    const w = std.Io.Dir.cwd();
    try w.createDirPath(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash/snapshots/rev1" }));
    try w.createDirPath(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash/refs" }));
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "models--Org--Flash/refs/main" }), .data = "rev1" });
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "models--Org--Flash/snapshots/rev1/config.json" }), .data = "{\"model_type\": \"inkling2_loop\", \"quantization\": {\"bits\": 6, \"group_size\": 32}, \"max_position_embeddings\": 65536}" });
    var weights: [8192]u8 = undefined;
    @memset(&weights, 'x');
    const header = "{\"language_model.fixture\":{\"dtype\":\"U8\",\"shape\":[8192],\"data_offsets\":[0,8192]}}";
    const model_bytes = try a.alloc(u8, 8 + header.len + weights.len);
    std.mem.writeInt(u64, model_bytes[0..8], header.len, .little);
    @memcpy(model_bytes[8..][0..header.len], header);
    @memcpy(model_bytes[8 + header.len ..], &weights);
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "models--Org--Flash/snapshots/rev1/model.safetensors" }), .data = model_bytes });

    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, root, "Org/Flash"));
    try std.testing.expect(has(out.written(), "family: Inkling 2 Mini (inkling2_loop)"));
    try std.testing.expect(has(out.written(), "format: 6-bit, group 32"));
    try std.testing.expect(has(out.written(), "context: 65536"));
    try std.testing.expect(has(out.written(), "weights: 0.00 GiB"));
    try std.testing.expect(has(out.written(), "memory floor:"));

    var refused: std.Io.Writer.Allocating = .init(a);
    try w.createDirPath(io, try std.fs.path.join(a, &.{ root, "models--Org--Draft/snapshots/rev2" }));
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "models--Org--Draft/snapshots/rev2/config.json" }), .data = "{\"model_type\": \"gemma3n\"}" });
    try std.testing.expectEqual(@as(u8, 1), try run(a, io, &refused.writer, null, root, "Org/Draft"));
    try std.testing.expect(has(refused.written(), "unsupported model_type gemma3n"));
}

fn has(text: []const u8, needle: []const u8) bool {
    if (std.mem.indexOf(u8, text, needle) != null) return true;
    std.debug.print("missing \"{s}\" in:\n{s}\n", .{ needle, text });
    return false;
}

test "issue 934: info reads the same large config and reports an oversized config with its limit" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const bytes = try a.alloc(u8, 8_668_620);
    @memset(bytes, ' ');
    const prefix = "{\"model_type\":\"inkling2_loop\",\"max_position_embeddings\":65536}";
    @memcpy(bytes[0..prefix.len], prefix);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = bytes });
    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, null, dir));
    try std.testing.expect(has(out.written(), "family: Inkling 2 Mini (inkling2_loop)"));
    try std.testing.expect(has(out.written(), "context: 65536"));
    const file = try tmp.dir.createFile(io, "config.json", .{});
    try file.setLength(io, 67_108_865);
    file.close(io);
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 1), try run(a, io, &out.writer, null, null, dir));
    try std.testing.expect(has(out.written(), "config.json is 67108865 bytes, over the 67108864-byte limit"));
}
