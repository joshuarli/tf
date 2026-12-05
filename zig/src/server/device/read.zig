//! The quick scan: what the OS lists without any GPU driver (sysctl, /proc and /sys).
const std = @import("std");
const builtin = @import("builtin");
const sys = @import("sys");
const machine = @import("machine.zig");
const parse = @import("parse.zig");
const Allocator = std.mem.Allocator;

pub const arch = @tagName(builtin.cpu.arch);

/// This machine as its OS lists it, in milliseconds: no driver is opened and no GPU is touched.
pub fn quick(a: Allocator, io: std.Io) !machine.Machine {
    return switch (builtin.os.tag) {
        .macos => parse.macos(a, arch, try macosText(a)),
        .linux => parse.linux(a, arch, try linuxTexts(a, io)),
        else => .{ .os = .other, .arch = arch, .ram = std.process.totalSystemMemory() catch 0 },
    };
}

/// The sysctl values a Mac's scan reads, written as `sysctl NAME...` prints them.
fn macosText(a: Allocator) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    var buf: [256]u8 = undefined;
    for ([_][:0]const u8{ "machdep.cpu.brand_string", "kern.osproductversion" }) |key| {
        var n = buf.len;
        if (std.c.sysctlbyname(key, &buf, &n, null, 0) != 0 or n == 0 or n > buf.len) continue;
        try w.print("{s}: {s}\n", .{ key, std.mem.trimEnd(u8, buf[0..n], "\x00") });
    }
    for ([_][:0]const u8{ "hw.memsize", "hw.ncpu", "hw.perflevel0.logicalcpu", "hw.perflevel1.logicalcpu", "iogpu.wired_limit_mb" }) |key| {
        var v: [8]u8 = @splat(0);
        var n: usize = v.len;
        if (std.c.sysctlbyname(key, &v, &n, null, 0) != 0) continue;
        const value: u64 = switch (n) {
            4 => std.mem.readInt(u32, v[0..4], .little),
            8 => std.mem.readInt(u64, &v, .little),
            else => continue,
        };
        try w.print("{s}: {d}\n", .{ key, value });
    }
    return out.written();
}

/// The /proc and /sys files a Linux scan reads; a missing one reads as empty.
fn linuxTexts(a: Allocator, io: std.Io) !parse.LinuxTexts {
    var t: parse.LinuxTexts = .{
        .meminfo = text(a, io, "/proc/meminfo"),
        .cpuinfo = text(a, io, "/proc/cpuinfo"),
        .os_release = text(a, io, "/etc/os-release"),
        .kernel = text(a, io, "/proc/sys/kernel/osrelease"),
    };
    var pci: std.ArrayList(parse.Pci) = .empty;
    var nvidia: std.ArrayList(parse.NvidiaInfo) = .empty;
    if (std.Io.Dir.cwd().openDir(io, "/sys/bus/pci/devices", .{ .iterate = true })) |dir| {
        var d = dir;
        defer d.close(io);
        var it = d.iterate();
        while (it.next(io) catch null) |entry| {
            const slot = try a.dupe(u8, entry.name);
            const class = text(a, io, try std.fmt.allocPrint(a, "/sys/bus/pci/devices/{s}/class", .{slot}));
            if (!std.mem.startsWith(u8, class, "0x03")) continue;
            const f: parse.Pci = .{
                .slot = slot,
                .class = class,
                .vendor = text(a, io, try std.fmt.allocPrint(a, "/sys/bus/pci/devices/{s}/vendor", .{slot})),
                .device = text(a, io, try std.fmt.allocPrint(a, "/sys/bus/pci/devices/{s}/device", .{slot})),
                .vram = text(a, io, try std.fmt.allocPrint(a, "/sys/bus/pci/devices/{s}/mem_info_vram_total", .{slot})),
            };
            try pci.append(a, f);
            if (machine.vendorOf(f.vendor) == .nvidia) try nvidia.append(a, .{ .slot = slot, .text = text(a, io, try std.fmt.allocPrint(a, "/proc/driver/nvidia/gpus/{s}/information", .{slot})) });
        }
    } else |_| {}
    std.mem.sort(parse.Pci, pci.items, {}, struct {
        fn less(_: void, x: parse.Pci, y: parse.Pci) bool {
            return std.mem.order(u8, x.slot, y.slot) == .lt;
        }
    }.less);
    t.pci = pci.items;
    t.nvidia = nvidia.items;
    var kfd: std.ArrayList([]const u8) = .empty;
    for (0..64) |node| {
        const props = text(a, io, try std.fmt.allocPrint(a, "/sys/class/kfd/kfd/topology/nodes/{d}/properties", .{node}));
        if (props.len == 0) break;
        try kfd.append(a, props);
    }
    t.kfd = kfd.items;
    return t;
}

/// A /proc or /sys file's text, streamed (procfs reports size 0); empty when it cannot be read.
fn text(a: Allocator, io: std.Io, path: []const u8) []const u8 {
    var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return "";
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var r = file.readerStreaming(io, &buf);
    return r.interface.allocRemaining(a, .limited(1 << 20)) catch "";
}
