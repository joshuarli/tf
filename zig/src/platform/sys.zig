//! The OS as TensorFold calls it, imported as `sys`: `c` is std.c, `DynLib` is each system's loader.

const std = @import("std");
const builtin = @import("builtin");

pub const c = std.c;
/// The environment setters, through libc.
pub const env = struct {
    pub extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    pub extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};
pub const environment = @import("environment.zig");
pub const atomic_file = @import("atomic_file.zig");
pub const folder_lock = @import("folder_lock.zig");

pub const posix = std.posix;

/// A library by path or by name. A bare name is never looked for in the working directory, on any system.
pub const DynLib = if (builtin.os.tag == .macos) MacDynLib else std.DynLib;
pub const memory_policy = @import("memory_policy.zig");
pub const machine = @import("machine.zig");
pub const optional_libraries = @import("optional_libraries.zig");

/// An environment variable's value, through libc.
pub fn getenv(name: [*:0]const u8) ?[:0]const u8 {
    return std.mem.span(c.getenv(name) orelse return null);
}

/// The CUDA driver's file name.
pub const cuda_driver = "libcuda.so.1";

/// std.DynLib on macOS, where dlopen would find a bare name in the working directory: mac_library.zig resolves it.
const MacDynLib = struct {
    inner: std.DynLib,

    pub const Error = error{FileNotFound};

    pub fn open(path: []const u8) Error!MacDynLib {
        return .{ .inner = @import("mac_library.zig").open(Dyld, path) orelse return error.FileNotFound };
    }
    pub fn openZ(path: [*:0]const u8) Error!MacDynLib {
        return open(std.mem.span(path));
    }
    pub fn close(self: *MacDynLib) void {
        self.inner.close();
    }
    pub fn lookup(self: *MacDynLib, comptime T: type, name: [:0]const u8) ?T {
        return self.inner.lookup(T, name);
    }
    const Dyld = struct {
        pub const Handle = std.DynLib;
        pub fn load(path: []const u8) ?Handle {
            return std.DynLib.open(path) catch null;
        }
        pub fn variable(name: [*:0]const u8) ?[]const u8 {
            return getenv(name);
        }
    };
};

pub const file_identity = @import("file_identity.zig");
/// Tests only: a body run in a forked child, so code that panics fails its test without ending the binary.
pub const isolate = @import("isolate.zig");
