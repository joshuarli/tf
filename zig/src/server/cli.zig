//! ``tensorfold serve`` flags: one table for parsing them and for ``capabilities --json``.
const std = @import("std");
const builtin = @import("builtin");
const api = @import("engine_api");
const Allocator = std.mem.Allocator;
pub const Kind = enum {
    value, // --flag VALUE or --flag=VALUE
    store_true, // --flag
    append, // repeatable --flag VALUE
};
pub const Flag = struct {
    name: []const u8,
    kind: Kind = .value,
    choices: []const []const u8 = &.{}, // argparse's choices; empty: any value of the flag's type.
    /// This binary honours the flag (and lists it in ``capabilities``); the rest are refused as unsupported.
    native: bool = false,
    native_values: ?[]const []const u8 = null, // The values it honours when only some of the choices.
    /// The value names a file or folder: a config file's relative one is read from that file's folder (cli_config.zig).
    path: bool = false,
};
/// The flags past the common ones the binary's backend serves, from its root's `serves` (test roots: none).
const native_serves: []const []const u8 = if (@hasDecl(@import("root"), "serves")) @import("root").serves else &.{};

fn served(comptime name: []const u8) bool {
    return servedBy(native_serves, name);
}

fn servedBy(list: []const []const u8, name: []const u8) bool {
    for (list) |x| if (std.mem.eql(u8, x, name)) return true;
    return false;
}

/// The CUDA build's own flags and variables (the Metal build refuses them).
const cuda_build = builtin.os.tag == .linux;

pub const metal_backend = "mlx";

/// Python serve flags plus this binary's native-only flags; supported flags are marked native.
pub const flags = [_]Flag{
    .{ .name = "--host", .native = true },
    .{ .name = "--allowed-host", .kind = .append, .native = true },
    .{ .name = "--allowed-origin", .kind = .append, .native = true },
    .{ .name = "--cors-origin", .kind = .append, .native = true },
    .{ .name = "--port", .native = true },
    .{ .name = "--config", .native = true }, // a TOML file of these flags, read first (cli_config.zig)
    .{ .name = "--unix-socket", .path = true, .native = true },
    .{ .name = "--name", .native = true },
    .{ .name = "--chat-template", .path = true, .native = true },
} ++ @import("admission_cli.zig").flags ++ @import("connection_cli.zig").flags ++ [_]Flag{
    .{ .name = "--alias", .kind = .append, .native = true },
    .{ .name = "--name-priority", .kind = .append, .native = true },
    .{ .name = "--api-key", .kind = .append, .native = true },
    .{ .name = "--api-key-file", .path = true, .native = true },
    .{ .name = "--metrics-open", .kind = .store_true, .native = true },
    .{ .name = "--dashboard", .kind = .store_true, .native = true },
    .{ .name = "--log-json", .kind = .store_true, .native = true },
    .{ .name = "--vision", .kind = .store_true, .native = true },
    .{ .name = "--context", .native = true },
    .{ .name = "--profile", .choices = &.{"stable"}, .native = true },
    .{ .name = "--max-tokens", .native = true },
    .{ .name = "--temperature", .native = true },
    .{ .name = "--prompt-seed", .kind = .store_true, .native = true },
    .{ .name = "--cache-salt-per-key", .kind = .store_true, .native = true },
    .{ .name = "--top-p", .native = true },
    .{ .name = "--top-k", .native = true },
    .{ .name = "--min-p", .native = true },
    .{ .name = "--instruct-sampling", .native = true },
    .{ .name = "--thinking", .kind = .store_true, .native = true },
    .{ .name = "--no-thinking", .kind = .store_true, .native = true },
    .{ .name = "--reasoning-effort", .choices = @import("fields.zig").efforts[1..], .native = true },
    .{ .name = "--thinking-budget", .native = true },
    .{ .name = "--thinking-reserve", .native = true },
    .{ .name = "--loop-guard", .kind = .store_true, .native = true },
    .{ .name = "--loop-guard-stop", .kind = .store_true, .native = true },
    .{ .name = "--tool-think-close", .kind = .store_true, .native = true },
    .{ .name = "--no-drafts", .kind = .store_true, .native = true },
    .{ .name = "--keep-warm", .native = true },
    .{ .name = "--register-high-hz", .native = true },
    .{ .name = "--idle-unload", .native = true },
    .{ .name = "--compact-at", .native = true },
    .{ .name = "--compact-keep", .native = true },
    .{ .name = "--compact-memory", .path = true, .native = true },
    .{ .name = "--slide", .kind = .store_true, .native = true },
    .{ .name = "--slide-drift-gate", .kind = .store_true, .native = true },
    .{ .name = "--slide-graph", .path = true, .native = true },
    .{ .name = "--drafter", .native = true },
    .{ .name = "--drafter-bits", .choices = &.{ "0", "4" }, .native = true },
    .{ .name = "--rope-yarn", .native = cuda_build },
    .{ .name = "--kv-cache", .choices = &.{ "bf16", "fp8" }, .native = true },
    .{ .name = "--prompt-precision", .choices = &.{ "bf16", "int8" }, .native = true },
    .{ .name = "--mtp-drafts", .native = served("--mtp-drafts") },
    .{ .name = "--mtp-confidence", .native = served("--mtp-confidence") },
    .{ .name = "--lane-kernels", .choices = &.{ "auto", "on", "off" } },
    .{ .name = "--prompt-cache-gib", .native = true },
    .{ .name = "--prompt-cache-disk", .path = true, .native = true },
    .{ .name = "--prompt-cache-over-cap", .kind = .store_true, .native = true },
    .{ .name = "--checkpoint-slots", .native = served("--checkpoint-slots") },
    .{ .name = "--spill-gib", .native = served("--spill-gib") },
    .{ .name = "--snapshot-dir", .native = true, .native_values = &.{"none"} },
    .{ .name = "--max-snapshots", .native = true, .native_values = &.{"0"} },
    .{ .name = "--parallel", .native = true },
    .{ .name = "--decode-share", .native = true },
    .{ .name = "--prefill-pass" },
    .{ .name = "--pass-cache-gib" },
    .{ .name = "--mlx-cache-gib" },
    .{ .name = "--no-update-check", .kind = .store_true, .native = true },
    .{ .name = "--backend", .choices = &.{ "auto", metal_backend }, .native = true },
    .{ .name = "--tp", .native = served("--tp") }, // 1 to 64; each family admits its own worlds
    .{ .name = "--pp", .native = served("--tp") }, // 1 until pipeline stages serve (#2005)
    .{ .name = "--rank", .native = served("--tp") },
    .{ .name = "--master", .native = served("--tp") },
    .{ .name = "--master-port", .native = served("--tp") },
    // the GPU engine's policy switches as key=value pairs, repeatable
    .{ .name = "--policy", .kind = .append, .native = served("--policy") },
    .{ .name = "--kv-dtype", .choices = &.{ "bf16", "int8", "int4" } },
    .{ .name = "--prefill-fp8", .kind = .store_true },
    .{ .name = "--no-prefill-fp8", .kind = .store_true },
    .{ .name = "--precision", .choices = &.{ "checkpoint", "full" }, .native = cuda_build },
    // the CUDA CLI's own: the GPU ordinal, and whole prompt chunks a call runs as staggered segments
    .{ .name = "--device", .native = cuda_build },
    .{ .name = "--segments", .native = cuda_build },
    .{ .name = "--loops", .native = cuda_build }, // a looped model's recurrent passes (Dory: 1 to 4)
    // the native server's own: shared prompt states (a harness) kept on disk for later sessions and servers
    .{ .name = "--learn", .kind = .store_true, .native = true },
    .{ .name = "--learn-dir", .path = true, .native = true },
    .{ .name = "--learn-gib", .native = true },
    .{ .name = "--learn-min-free-gib", .native = true },
    .{ .name = "--learn-conversations", .kind = .store_true, .native = true },
    .{ .name = "--learn-daily-gib", .native = true },
    // the native server's own: drafts copied from a record of the token ids earlier requests read and wrote
    .{ .name = "--recall", .kind = .store_true, .native = true },
    .{ .name = "--recall-dir", .path = true, .native = true },
    .{ .name = "--recall-gib", .native = true },
    .{ .name = "--recall-read-only", .kind = .store_true, .native = true },
    // the native server's own: Cortheon's reasoning program and server-run web research for every chat request
    .{ .name = "--cortheon", .kind = .store_true, .native = true },
    .{ .name = "--execution-witness", .kind = .store_true, .native = true }, // GET /v1/execution/witness (witness.zig)
};

pub const env = [_][]const u8{
    "TENSORFOLD_API_KEY", "TENSORFOLD_NO_LIVE", "TENSORFOLD_SEED_SALT", "TENSORFOLD_REQUEST_LOG",
    "TENSORFOLD_REQUEST_JOURNAL", "TENSORFOLD_TOOL_ID_KEY_FILE", "TENSORFOLD_PHASE_METRICS",
    "TENSORFOLD_DEVICE_CHECK", "HF_HOME", "HF_HUB_CACHE", "BRAVE_SEARCH_API_KEY",
    "INKLING_DRAFTER", "INKLING_DRAFTER_BITS", "INKLING_LOAD_LIMIT_GB", "INKLING_PROFILE",
    "INKLING_PREFIX_REUSE", "INKLING_ROLLBACK_ROWS", "INKLING_FORK_WINDOW", "INKLING_FORK_INTERVAL",
};
pub const Args = @import("cli_args.zig").Args;

/// A usage error's message (argparse's ``error:`` line); the caller exits 2.
pub const Usage = struct { message: []const u8 = "" };

pub fn find(name: []const u8) ?Flag {
    for (flags) |f| if (std.mem.eql(u8, f.name, name)) return f;
    return null;
}

pub fn fail(u: *Usage, a: Allocator, comptime fmt: []const u8, args: anytype) error{ Usage, OutOfMemory } {
    u.message = try std.fmt.allocPrint(a, fmt, args);
    return error.Usage;
}

/// ``serve`` arguments as the switch passes them: the model and full flag names.
pub fn parse(a: Allocator, argv: []const []const u8, u: *Usage) error{ Usage, OutOfMemory }!Args {
    var out: Args = .{};
    var repeated: Repeated = .{};
    var disk_named = false;
    var disk_legacy: ?[]const u8 = null;
    var model: ?[]const u8 = null;
    var tcp_flag: ?[]const u8 = null;
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const token = argv[i];
        if (!std.mem.startsWith(u8, token, "--")) {
            if (model != null) return fail(u, a, "unrecognized arguments: {s}", .{token});
            model = token;
            continue;
        }
        const eq = std.mem.indexOfScalar(u8, token, '=');
        const name = token[0 .. eq orelse token.len];
        const flag = find(name) orelse return fail(u, a, "unrecognized arguments: {s}", .{token});
        var value: ?[]const u8 = null;
        if (flag.kind != .store_true) {
            if (eq) |e| value = token[e + 1 ..] else {
                i += 1;
                if (i >= argv.len) return fail(u, a, "argument {s}: expected one argument", .{name});
                if (std.mem.eql(u8, name, "--prompt-cache-disk") and std.mem.startsWith(u8, argv[i], "--"))
                    return fail(u, a, "argument {s}: expected one argument", .{name});
                value = argv[i];
            }
        } else if (eq != null) return fail(u, a, "argument {s}: ignored explicit argument '{s}'", .{ name, token[eq.? + 1 ..] });
        if (std.mem.eql(u8, name, "--config")) return fail(u, a, "argument --config: serve reads it before its other flags; it cannot appear here", .{});
        if (std.mem.eql(u8, name, "--prompt-cache-disk")) {
            if (disk_legacy) |old| return fail(u, a, "argument {s}: not allowed with {s}", .{ name, old });
            disk_named = true;
        } else if (std.mem.eql(u8, name, "--learn-dir") or std.mem.eql(u8, name, "--learn-conversations")) {
            if (disk_named) return fail(u, a, "argument {s}: not allowed with --prompt-cache-disk", .{name});
            disk_legacy = name;
        }
        if (std.mem.eql(u8, name, "--host") or std.mem.eql(u8, name, "--port")) tcp_flag = name;
        try one(a, &out, &repeated, flag, value, u);
    }
    if (out.unix_socket != null) if (builtin.os.tag == .windows) return fail(u, a, "argument --unix-socket: not served on Windows", .{}) else if (tcp_flag) |t| return fail(u, a, "argument --unix-socket: not allowed with {s}", .{t});
    out.model = model orelse return fail(u, a, "the following arguments are required: model", .{});
    try ranks(u, a, out);
    try @import("cli_late.zig").check(a, out, &repeated, u);
    out.alias = repeated.alias.items;
    out.name_priority = repeated.priorities.items;
    out.api_key = repeated.keys.items;
    out.allowed_host = repeated.hosts.items;
    out.allowed_origin = repeated.origins.items;
    out.cors_origin = repeated.cors.items;
    var env_buf: [192]u8 = undefined; // a prefill variable the lane host would misread: refused here, by name
    if (api.prefill_env.problem(&env_buf)) |why| return fail(u, a, "{s}", .{why});
    return out;
}

/// One flag's own checks and its effect on `out`; a config file's entry is checked with it before the merge.
pub fn one(a: Allocator, out: *Args, repeated: *Repeated, flag: Flag, value: ?[]const u8, u: *Usage) error{ Usage, OutOfMemory }!void {
    // --profile names its own refusals (apply); other flags keep the table's generic invalid-choice line
    if (value) |v| if (flag.choices.len > 0 and !std.mem.eql(u8, flag.name, "--profile")) for (flag.choices) |c| {
        if (std.mem.eql(u8, c, v)) break;
    } else return fail(u, a, "argument {s}: invalid choice: '{s}'", .{ flag.name, v });
    if (!flag.native) return fail(u, a, "{s} is not served by the native engine yet", .{flag.name});
    if (flag.native_values) |allowed| if (value) |v| for (allowed) |x| {
        if (std.mem.eql(u8, x, v)) break;
    } else return fail(u, a, "{s} {s} is not served by the native engine", .{ flag.name, v });
    try apply(a, out, flag.name, value, u, repeated);
}

pub fn int(u: *Usage, a: Allocator, name: []const u8, v: []const u8) error{ Usage, OutOfMemory }!i64 {
    return std.fmt.parseInt(i64, std.mem.trim(u8, v, " "), 10) catch fail(u, a, "argument {s}: invalid int value: '{s}'", .{ name, v });
}
pub fn float(u: *Usage, a: Allocator, name: []const u8, v: []const u8) error{ Usage, OutOfMemory }!f64 {
    return @import("fields.zig").pyFloat(v) orelse fail(u, a, "argument {s}: invalid float value: '{s}'", .{ name, v });
}

/// A finite GiB count from 0 (off) to below 2^34, whose bytes fit a u64.
pub fn gib(u: *Usage, a: Allocator, name: []const u8, v: []const u8) error{ Usage, OutOfMemory }!f64 {
    const g = try float(u, a, name, v);
    if (!std.math.isFinite(g) or g < 0 or g >= 1 << 34) return fail(u, a, "argument {s}: expected GiB from 0 (off) to below 2^34: '{s}'", .{ name, v });
    return g;
}

pub const Repeated = struct { alias: std.ArrayList([]const u8) = .empty, priorities: std.ArrayList([]const u8) = .empty, keys: std.ArrayList([]const u8) = .empty, hosts: std.ArrayList([]const u8) = .empty, origins: std.ArrayList([]const u8) = .empty, cors: std.ArrayList([]const u8) = .empty };

fn apply(a: Allocator, out: *Args, name: []const u8, value: ?[]const u8, u: *Usage, repeated: *Repeated) error{ Usage, OutOfMemory }!void {
    const v = value orelse "";
    const is = struct {
        fn f(x: []const u8, y: []const u8) bool {
            return std.mem.eql(u8, x, y);
        }
    }.f;
    if (is(name, "--allowed-host")) {
        if (!@import("request_guard.zig").validHost(v)) return fail(u, a, "argument --allowed-host: expected a hostname or bracketed IP without a port: '{s}'", .{v});
        return repeated.hosts.append(a, v);
    }
    if (is(name, "--allowed-origin") or is(name, "--cors-origin")) {
        if (!@import("request_guard.zig").validOrigin(v)) return fail(u, a, "argument {s}: expected http(s)://HOST[:PORT] with no path or userinfo: '{s}'", .{ name, v });
        return if (is(name, "--cors-origin")) repeated.cors.append(a, v) else repeated.origins.append(a, v);
    }
    if (try cudaFlag(a, out, name, v, u) or try gpuFlag(a, out, name, v, u)) return;
    if (@import("cli_fsr.zig").apply(out, name, v) catch |err| return fail(u, a, "argument {s}: {s}", .{ name, @errorName(err) })) return;
    if (is(name, "--chat-template")) {
        out.chat_template = v;
        return;
    }
    if (is(name, "--profile")) {
        if (is(v, "fast-exact")) return fail(u, a, "argument --profile: fast-exact is not yet qualified: it needs solo, concurrent 1/2/4/8 and resumed runs equal to stable, and a measurement where no served cell for its family gets slower", .{});
        if (is(v, "fast")) return fail(u, a, "argument --profile: fast is not planned: a speed mode that changes output tokens is not shipped, so the arithmetic class has no profile to join", .{});
        out.profile = std.meta.stringToEnum(api.profile.Profile, v) orelse
            return fail(u, a, "argument --profile: unknown profile '{s}': stable is the only served profile", .{v});
        return;
    }
    if (try @import("admission_cli.zig").apply(a, &out.admission, name, v, u)) return;
    if (try @import("connection_cli.zig").apply(a, &out.connections, name, v, u)) return;
    if (is(name, "--host")) out.host = v else if (is(name, "--port")) {
        const p = try int(u, a, name, v);
        if (p < 0 or p > 65535) return fail(u, a, "argument --port: invalid port: '{s}'", .{v});
        out.port = @intCast(p);
    } else if (is(name, "--unix-socket")) out.unix_socket = v else if (is(name, "--name")) out.name = v else if (is(name, "--alias")) try repeated.alias.append(a, v) else if (is(name, "--name-priority")) try repeated.priorities.append(a, v) else if (is(name, "--api-key")) try repeated.keys.append(a, v) else if (is(name, "--api-key-file")) out.api_key_file = v else if (is(name, "--metrics-open")) out.metrics_open = true else if (is(name, "--log-json")) out.log_json = true else if (is(name, "--context")) out.context = try int(u, a, name, v) else if (is(name, "--prompt-cache-gib")) out.prompt_cache_gib = try gib(u, a, name, v) else if (is(name, "--prompt-cache-over-cap")) out.prompt_cache_over_cap = true else if (is(name, "--decode-share")) {
        out.decode_share = try float(u, a, name, v);
        if (!(out.decode_share.? >= 0 and out.decode_share.? < 1)) return fail(u, a, "argument --decode-share: expected a share from 0 to under 1: '{s}'", .{v});
    } else if (is(name, "--prompt-seed")) out.prompt_seed = true else if (is(name, "--cache-salt-per-key")) out.cache_salt_per_key = true else if (is(name, "--max-tokens")) out.max_tokens = try int(u, a, name, v) else if (is(name, "--temperature")) out.temperature = try float(u, a, name, v) else if (is(name, "--top-p")) out.top_p = try float(u, a, name, v) else if (is(name, "--top-k")) out.top_k = try int(u, a, name, v) else if (is(name, "--min-p")) out.min_p = try float(u, a, name, v) else if (is(name, "--instruct-sampling")) out.instruct_sampling = if (try @import("family_sampling.zig").pairsProblem(a, v)) |why| return fail(u, a, "argument {s}: {s}: '{s}'", .{ name, why, v }) else v else if (is(name, "--thinking")) out.thinking = true else if (is(name, "--no-thinking")) out.thinking = false else if (is(name, "--reasoning-effort")) out.reasoning_effort = v else if (is(name, "--thinking-budget")) out.thinking_budget = try int(u, a, name, v) else if (is(name, "--thinking-reserve")) out.thinking_reserve = try int(u, a, name, v) else if (is(name, "--loop-guard")) out.loop_guard = true else if (is(name, "--loop-guard-stop")) out.loop_guard_stop = true else if (is(name, "--tool-think-close")) out.tool_think_close = true else if (is(name, "--execution-witness")) out.execution_witness = true else if (is(name, "--drafter")) out.drafter = v else if (is(name, "--drafter-bits")) {
        const bits = try int(u, a, name, v);
        if (bits != 0 and bits != 4) return fail(u, a, "argument --drafter-bits: expected 0 or 4: '{s}'", .{v});
        out.drafter_bits = @intCast(bits);
    } else if (is(name, "--kv-cache")) out.kv_cache = v else if (is(name, "--prompt-precision")) out.prompt_precision = v else if (is(name, "--no-drafts")) out.no_drafts = true else if (is(name, "--keep-warm")) out.keep_warm = try int(u, a, name, v) else if (is(name, "--idle-unload")) out.idle_unload = try int(u, a, name, v) else if (is(name, "--compact-at")) {
        out.compact_auto = std.mem.eql(u8, v, "auto");
        out.compact_fraction = null;
        if (!out.compact_auto) {
            const f = try float(u, a, name, v);
            if (!(f > 0 and f <= 1)) return fail(u, a, "argument --compact-at: expected auto or a fraction in (0, 1]: '{s}'", .{v});
            out.compact_fraction = f;
        }
    } else if (is(name, "--compact-keep")) {
        const n = try int(u, a, name, v);
        if (n < 0) return fail(u, a, "argument --compact-keep: expected a token count from 0: '{s}'", .{v});
        out.compact_keep = @intCast(n);
    } else if (is(name, "--compact-memory")) out.compact_memory = v else if (is(name, "--parallel")) out.parallel, out.parallel_named = .{ v, true } else if (is(name, "--backend")) out.backend = v;
}

/// ``--parallel``: "auto" is up to 8 requests at once; a number caps it.
pub fn parallel(text: []const u8) ?u32 {
    const t = std.mem.trim(u8, text, " ");
    if (std.ascii.eqlIgnoreCase(t, "auto")) return 8;
    const n = std.fmt.parseInt(i64, t, 10) catch return null;
    return @intCast(@max(1, @min(n, 4096)));
}
/// ``--parallel`` named a number (an engine that fits fewer refuses), not "auto" (it serves what fits).
pub fn parallelFixed(text: []const u8) bool {
    return !std.ascii.eqlIgnoreCase(std.mem.trim(u8, text, " "), "auto") and parallel(text) != null;
}
/// What a server asks of its engine, from its flags.
pub fn request(a: Allocator, dir: []const u8, model_type: []const u8, args: Args) !api.Open {
    _ = a;
    return .{
        .dir = dir,
        .model_type = model_type,
        .context = args.context,
        .lanes = parallel(args.parallel) orelse 8,
        .lanes_fixed = parallelFixed(args.parallel),
        .drafts = !args.no_drafts,
        .drafter = args.drafter,
        .drafter_name = args.drafter_name orelse args.drafter,
        .drafter_bits = args.drafter_bits,
        .rope_yarn = args.rope_yarn,
        .kv8 = std.mem.eql(u8, args.kv_cache, "fp8"),
        .prompt_int8 = std.mem.eql(u8, args.prompt_precision, "int8"),
        .prompt_cache_gib = args.prompt_cache_gib,
        .prompt_cache_over_cap = args.prompt_cache_over_cap,
        .ssd_experts_gib = args.ssd_experts_gib,
        .ple_on_ssd = args.ple_on_ssd,
        .fsr_trace = args.fsr_trace,
        .decode_share = args.decode_share,
        .device = args.device,
        .segments = args.segments,
        .loops = args.loops,
        .precision = args.precision,
        .mtp_drafts = args.mtp_drafts,
        .mtp_confidence = args.mtp_confidence,
        .keep = args.checkpoint_slots,
        .tp = args.tp,
        .execution_witness = args.execution_witness,
        .rank = args.rank,
        .given = .{ .tp = args.tp_given, .rank = args.rank_given },
        .master = args.master,
        .master_port = args.master_port,
        .policy = args.policy,
    };
}
/// ``capabilities --json`` (cli_capabilities.zig): the engine side, then the table's native flags and variables.
pub const Engines = @import("cli_capabilities.zig").Engines;
pub const capabilities = @import("cli_capabilities.zig").capabilities;
/// The CUDA build's and GPU engine's flag parsers (cli_gpu_flags.zig).
pub const cudaFlag = @import("cli_gpu_flags.zig").cudaFlag;
pub const gpuFlag = @import("cli_gpu_flags.zig").gpuFlag;
pub const ranks = @import("cli_gpu_flags.zig").ranks;
const cli = @This();
/// The private flag helpers cli_test.zig checks.
pub const Test = if (builtin.is_test) struct {
    pub const cuda_build = cli.cuda_build;
    pub const native_serves = cli.native_serves;
    pub const servedBy = cli.servedBy;
    pub const cudaFlag = cli.cudaFlag;
    pub const gpuFlag = cli.gpuFlag;
    pub const ranks = cli.ranks;
} else struct {};
