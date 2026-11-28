//! Inkling-only TensorFold: the native Metal server and the Inkling 2 Mini checks.
const std = @import("std");
const builtin = @import("builtin");
const server_build = @import("zig/build/server.zig");

comptime {
    const required = std.mem.trim(u8, @embedFile(".zig-version"), "\r\n");
    if (!std.mem.eql(u8, builtin.zig_version_string, required))
        @compileError("TensorFold's Zig engine requires Zig " ++ required);
}

fn module(b: *std.Build, target: std.Build.ResolvedTarget, root: []const u8, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path(root), .target = target, .optimize = optimize, .link_libc = true });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.option(std.builtin.OptimizeMode, "optimize", "debug, safe, fast or small (default fast)") orelse .fast;
    const version = b.option([]const u8, "version", "Release version, exactly MAJOR.MINOR.PATCH");
    const manifest = @import("build.zig.zon");
    const options = b.addOptions();
    options.addOption([]const u8, "version", version orelse manifest.version);
    options.addOption(bool, "is_release", version != null);
    options.addOption(bool, "slide_test_hooks", false);

    const profile = b.createModule(.{ .root_source_file = b.path("zig/src/core/profile.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const metal = module(b, target, "zig/src/metal/metal.zig", optimize);
    metal.addImport("profile", profile);
    const unsupported: ?*std.Build.Step.Fail = if (target.result.os.tag == .macos) null else
        b.addFail("Inkling 2 Mini inference requires macOS Metal; this target is not supported");
    if (unsupported == null) {
        metal.linkFramework("Metal", .{});
        metal.linkFramework("Foundation", .{});
        metal.linkFramework("IOSurface", .{});
        metal.linkSystemLibrary("objc", .{});
    }
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = target, .optimize = optimize });
    const lanes = module(b, target, "zig/src/core/lanes/lanes.zig", optimize);
    const api = module(b, target, "zig/src/core/engine_api.zig", optimize);
    api.addImport("lanes", lanes);
    api.addImport("profile", profile);
    const checkpoint_config = module(b, target, "zig/src/core/checkpoint_config.zig", optimize);
    const bf16_round = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_round.zig"), .target = target, .optimize = optimize });
    const flashnext_memory = module(b, target, "zig/src/families/flashnext/load_memory.zig", optimize);
    const save_guard = module(b, target, "zig/src/core/save_guard.zig", optimize);
    const draft_ids = blk: {
        const wf = b.addWriteFiles();
        _ = wf.addCopyFile(b.path("zig/src/families/nemotron/draft_ids.txt"), "draft_ids.txt");
        const src = wf.add("draft_ids.zig", "pub const text = @embedFile(\"draft_ids.txt\");\n");
        break :blk b.createModule(.{ .root_source_file = src });
    };
    const living = module(b, target, "zig/src/living/living.zig", optimize);
    const engine = module(b, target, "zig/src/tensorfold.zig", optimize);
    const exlr8 = @import("zig/build/exlr8.zig").coreAlias(b, target, optimize, engine);
    engine.addImport("core", engine);
    engine.addImport("metal", metal);
    engine.addImport("profile", profile);
    engine.addImport("bf16_round", bf16_round);
    engine.addImport("checkpoint_config", checkpoint_config);
    engine.addImport("save_guard", save_guard);
    engine.addImport("kernel_sources", sources);
    engine.addImport("nemotron_draft_ids", draft_ids);
    engine.addImport("lanes", lanes);
    engine.addImport("living", living);
    engine.addImport("engram_hash_core", module(b, target, "zig/src/families/deepseek_v41/engram_hash.zig", optimize));
    engine.addImport("inkling2_config", module(b, target, "zig/src/families/inkling2/config.zig", optimize));
    _ = @import("zig/build/qwen27.zig").engineModules(b, target, metal, sources, engine);
    const engines = module(b, target, "zig/src/native/metal.zig", optimize);
    engines.addImport("metal", metal);
    engines.addImport("engine_api", api);
    engines.addImport("tensorfold", engine);
    const tokenizer = module(b, target, "zig/src/core/tokenizer/tokenizer.zig", .ReleaseSafe);
    tokenizer.addImport("checkpoint_eos", b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/eos.zig"), .target = target, .optimize = .ReleaseSafe }));
    const template = module(b, target, "zig/src/core/template/template.zig", .ReleaseSafe);
    const cli = module(b, target, "zig/src/cli/cli.zig", .ReleaseSafe);
    cli.addImport("native_engines", engines);
    cli.addImport("core", engine);
    cli.addImport("checkpoint_config", checkpoint_config);
    cli.addImport("exlr8", exlr8);
    cli.addImport("flashnext_memory", flashnext_memory);

    const exe = b.addExecutable(.{
        .name = "tensorfold-native",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/src/server/main.zig"),
            .target = target,
            .optimize = .ReleaseSafe,
            .link_libc = true,
            .imports = &.{
                .{ .name = "core", .module = engine },
                .{ .name = "engine_api", .module = api },
                .{ .name = "tokenizer", .module = tokenizer },
                .{ .name = "template", .module = template },
                .{ .name = "native_engines", .module = engines },
                .{ .name = "living", .module = living },
                .{ .name = "checkpoint_cli", .module = cli },
            },
        }),
    });
    exe.root_module.addOptions("build_options", options);
    exe.root_module.addImport("checkpoint_config", checkpoint_config);
    exe.root_module.addImport("save_guard", save_guard);
    exe.root_module.addImport("exlr8", exlr8);
    _ = server_build.addTo(b, exe.root_module, target, .ReleaseSafe);
    const native = b.step("native", "tensorfold-native serving Inkling 2 Mini over Metal into zig-out/native/bin");
    if (unsupported) |fail| native.dependOn(&fail.step);
    native.dependOn(&b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "native/bin" } } }).step);

    const test_step = b.step("test", "Inkling 2 Mini host, scheduler, served and Metal kernel checks");
    if (unsupported) |fail| test_step.dependOn(&fail.step);
    const host = module(b, target, "zig/src/families/inkling2_loop/host_test.zig", .Debug);
    host.addImport("tokenizer", tokenizer);
    host.addImport("template", template);
    host.addImport("inkling2_config", module(b, target, "zig/src/families/inkling2/config.zig", .Debug));
    const inkling_prompt = module(b, target, "zig/src/families/inkling2/prompt.zig", .Debug);
    inkling_prompt.addImport("tokenizer", tokenizer);
    inkling_prompt.addImport("template", template);
    host.addImport("inkling2_prompt", inkling_prompt);
    host.addImport("core", module(b, target, "zig/src/core/root.zig", .Debug));
    const host_run = b.addRunArtifact(b.addTest(.{ .root_module = host }));
    host_run.has_side_effects = true;
    b.step("test-inkling2-loop-host", "Inkling 2 Mini's config, tokenizer, template and refusals").dependOn(&host_run.step);
    test_step.dependOn(&host_run.step);
    const prefix = module(b, target, "zig/src/native/inkling2_loop_prefix.zig", .Debug);
    const prefix_run = b.addRunArtifact(b.addTest(.{ .root_module = prefix }));
    b.step("test-inkling2-loop-prefix", "Inkling 2 Mini's retained-state prefix rule").dependOn(&prefix_run.step);
    test_step.dependOn(&prefix_run.step);

    const gpu_memory = b.createModule(.{ .root_source_file = b.path("zig/src/gpu_memory.zig"), .target = target, .optimize = .Debug });
    const readers = module(b, target, "zig/src/core/root.zig", .Debug);
    readers.addImport("tokenizer", tokenizer);
    readers.addImport("gpu_memory", gpu_memory);
    const family_config = module(b, target, "zig/src/families/inkling2/config.zig", .Debug);
    const family = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2_loop/family.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "core", .module = readers },
            .{ .name = "inkling2_config", .module = family_config },
        },
    });
    const family_host = b.createModule(.{
        .root_source_file = b.path("zig/src/native/inkling2_loop_host.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "engine_api", .module = api }, .{ .name = "tensorfold", .module = engine } },
    });
    const fixtures = b.addWriteFiles();
    _ = fixtures.addCopyFile(b.path("zig/src/families/inkling2_loop/fixtures/prompts.json"), "prompts.json");
    const prompts = b.createModule(.{ .root_source_file = fixtures.add("inkling_prompts.zig", "pub const text = @embedFile(\"prompts.json\");\n") });
    const served = b.createModule(.{
        .root_source_file = b.path("zig/src/native/inkling2_loop_spec_test.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "engine_api", .module = api }, .{ .name = "tensorfold", .module = engine }, .{ .name = "inkling_prompts", .module = prompts } },
    });
    const prefix_check = b.createModule(.{
        .root_source_file = b.path("zig/src/native/inkling2_loop_prefix_check.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "inkling", .module = family } },
    });
    const kernel_tests = [_]struct { name: []const u8, root: []const u8 }{
        .{ .name = "test-inkling2-loop-dense", .root = "zig/src/families/inkling2_loop/dense_test.zig" },
        .{ .name = "test-inkling2-loop-affine", .root = "zig/src/families/inkling2_loop/affine_test.zig" },
        .{ .name = "test-inkling2-loop-dflash2", .root = "zig/src/families/inkling2_loop/dflash_test.zig" },
    };
    const lint = b.step("lint", "Compile every Inkling check without running it");
    if (unsupported) |fail| lint.dependOn(&fail.step);
    lint.dependOn(&b.addTest(.{ .root_module = host }).step);
    lint.dependOn(&b.addTest(.{ .root_module = prefix }).step);
    lint.dependOn(&b.addTest(.{ .root_module = family }).step);
    lint.dependOn(&b.addTest(.{ .root_module = family_host }).step);
    lint.dependOn(&b.addTest(.{ .root_module = served }).step);
    lint.dependOn(&b.addTest(.{ .root_module = prefix_check }).step);
    for (kernel_tests) |t| {
        const m = b.createModule(.{
            .root_source_file = b.path(t.root),
            .target = target,
            .optimize = .Debug,
            .link_libc = true,
            .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = readers }, .{ .name = "inkling2_config", .module = family_config }, .{ .name = "tensorfold", .module = engine } },
        });
        lint.dependOn(&b.addTest(.{ .root_module = m }).step);
        const step = b.step(t.name, t.root);
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
        test_step.dependOn(step);
    }
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family_host, .filters = &.{"inkling scheduler:"} })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = served, .filters = &.{ "inkling served speculation:", "the registry's open", "the drafter comes from", "drafter bits", "copy drafts", "prefix reuse defaults", "a bad INKLING_LOAD_LIMIT_GB", "inkling host:" } })).step);
    b.step("tf-inkling2-prefix-check", "Compare retained state to identical replay and full prefill").dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-inkling2-prefix-check", .root_module = prefix_check }), .{}).step);

    @import("zig/build/sys.zig").wire(b);
}
