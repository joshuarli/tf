const std = @import("std");

pub fn skipIfRoot() error{SkipZigTest}!void {
    // Root bypasses permission bits.
    if (std.c.geteuid() == 0) return error.SkipZigTest;
}
