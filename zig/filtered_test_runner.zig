const std = @import("std");
const builtin = @import("builtin");
const runner = @import("default_runner.zig");
const filter = @import("test_filter.zig").text;

pub const std_options = runner.std_options;

pub fn main(init: std.process.Init.Minimal) !void {
    if (filter.len != 0) for (builtin.test_functions) |test_fn| {
        if (std.mem.indexOf(u8, test_fn.name, filter) != null) return runner.main(init);
    };
    std.debug.print("The Inkling test filter matched no tests.\n", .{});
    return error.NoMatchingTests;
}
