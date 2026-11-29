//! Parsed ``tensorfold serve`` arguments, kept beside flag parsing and validation.
const std = @import("std");
const api = @import("engine_api");

pub const Args = struct {
    admission: @import("request_admission.zig").Limits = .{},
    connections: @import("connection_cli.zig").Args = .{},
    model: []const u8 = "",
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    unix_socket: ?[]const u8 = null,
    name: []const u8 = "",
    chat_template: ?[]const u8 = null,
    alias: []const []const u8 = &.{},
    name_priority: []const []const u8 = &.{},
    api_key: []const []const u8 = &.{},
    allowed_host: []const []const u8 = &.{},
    allowed_origin: []const []const u8 = &.{},
    cors_origin: []const []const u8 = &.{},
    api_key_file: ?[]const u8 = null,
    metrics_open: bool = false,
    log_json: bool = false, // --log-json: access, ended and refused lines as one JSON object each
    context: ?i64 = null,
    profile: api.profile.Profile = .stable,
    // Kept prompt states' budget: 0 disables them; null uses RAM left after loading.
    prompt_cache_gib: ?f64 = null,
    ssd_experts_gib: ?f64 = null,
    ple_on_ssd: bool = false,
    fsr_trace: ?[]const u8 = null,
    // Reply share x: prompt owes 1 - x; null uses environment time share only.
    decode_share: ?f64 = null,
    prompt_cache_over_cap: bool = false, // a --prompt-cache-gib past that is kept, not refused
    max_tokens: i64 = 4096,
    temperature: ?f64 = null,
    prompt_seed: bool = false,
    cache_salt_per_key: bool = false,
    top_p: ?f64 = null,
    top_k: ?i64 = null,
    min_p: ?f64 = null,
    instruct_sampling: ?[]const u8 = null, // none, card or name=value pairs: thinking-off sampled chats' set
    thinking: bool = true,
    reasoning_effort: ?[]const u8 = null,
    thinking_budget: i64 = 0,
    thinking_reserve: i64 = 0,
    loop_guard: bool = false,
    loop_guard_stop: bool = false, // the reply ends where the loop guard fires (implies --loop-guard)
    tool_think_close: bool = false, // a required or named tool call closes thinking in time for the call
    no_drafts: bool = false,
    keep_warm: i64 = 900, // seconds the idle keepalive runs after the last request ends (0: off)
    // Seconds idle past the last request before closing (0: never; next request reloads).
    idle_unload: i64 = 0,
    compact_auto: bool = false,
    compact_fraction: ?f64 = null,
    compact_keep: ?u32 = null,
    compact_memory: ?[]const u8 = null,
    drafter: ?[]const u8 = null,
    drafter_name: ?[]const u8 = null, // retained before hub resolution for the engine's serving line
    drafter_bits: u8 = 4,
    rope_yarn: ?f64 = null, // YaRN with this factor over the checkpoint's trained window (Qwen3.5/3.6 on CUDA)
    kv_cache: []const u8 = "bf16", // fp8: e4m3 attention caches with a scale a row, about twice the context
    prompt_precision: []const u8 = "bf16", // int8: prompt matmuls quantize their inputs to int8 a 64-input group
    parallel: []const u8 = "auto",
    parallel_named: bool = false, // --parallel was on the command line: TENSORFOLD_PARALLEL then stays out of the way
    backend: []const u8 = "auto",
    device: ?u32 = null,
    segments: ?u32 = null,
    loops: ?u32 = null, // passes over a looped model's recurrent block (null: the checkpoint's own)
    precision: ?api.Precision = null, // an NVFP4 checkpoint's math on CUDA: NVIDIA's own (checkpoint) or full precision
    mtp_drafts: ?u32 = null,
    mtp_confidence: ?f64 = null,
    checkpoint_slots: ?i64 = null,
    spill_gib: ?f64 = null, // disk for states evicted from the prompt cache, every model together (null or 0: off)
    tp: u32 = 1,
    rank: u32 = 0,
    tp_given: bool = false, // --tp named on the command line (a family's rank aliases fill it otherwise)
    rank_given: bool = false,
    master: []const u8 = "",
    master_port: u16 = 29551,
    policy: []const u8 = "", // every --policy joined by commas
    execution_witness: bool = false, // a read-scoped snapshot of the engine, binary, text and settings that serve
    // Cortheon's program, pre-build research, and server-run cortheon_search/cortheon_fetch.
};
