//! Method and path dispatch for the Inkling serve path: health, models, chat and completions.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const http_conn = @import("http_conn.zig");
const http_body = @import("http_body.zig");
const auth = @import("auth.zig");
const openai = @import("openai.zig");
const cancel_ids = @import("cancel_ids.zig");
const status = @import("status_routes.zig");
const request_gate = @import("request_gate.zig");
const admission = @import("request_admission.zig");
const load_metrics = @import("load_metrics.zig");
const flush = @import("cache_flush.zig");
const log = @import("log.zig");
const wait = @import("wait_reason.zig");
const Server = @import("server.zig").Server;
const Conn = http_conn.Conn;
const Allocator = std.mem.Allocator;

pub fn dispatch(srv: *Server, conn: *Conn, a: Allocator) void {
    const m = conn.method;
    if (!std.mem.eql(u8, m, "POST") and !consumeBody(conn, a)) return;
    if (std.mem.eql(u8, m, "GET")) return get(srv, conn, a);
    if (std.mem.eql(u8, m, "POST")) return post(srv, conn, a);
    const message = std.fmt.allocPrint(a, "Unsupported method ({s})", .{http_conn.pyRepr(a, m) catch m}) catch return;
    conn.sendError(a, 501, message, null) catch {};
}

fn consumeBody(conn: *Conn, a: Allocator) bool {
    const body = http_body.read(conn, a, http_body.unread_limit) catch {
        conn.close = true;
        conn.sendError(a, 500, "out of memory", null) catch {};
        return false;
    };
    switch (body) {
        .ok => return true,
        .refused => |message| {
            conn.sendError(a, 400, message, null) catch {};
            return false;
        },
    }
}

/// Python's ``json.dumps(payload)`` sent as a JSON reply.
pub fn sendValue(conn: *Conn, a: Allocator, code: u16, payload: json.Value) void {
    const body = json.stringify(a, payload, .{}) catch return;
    conn.sendJson(code, body);
}

pub fn unknown(conn: *Conn, a: Allocator) void {
    const message = std.fmt.allocPrint(a, "unknown path {s}", .{conn.requestPath(a)}) catch return;
    const body = std.fmt.allocPrint(a, "{{\"error\": {{\"message\": {s}}}}}", .{json.quote(a, message, .{}) catch return}) catch return;
    conn.sendJson(404, body);
}

fn get(srv: *Server, conn: *Conn, a: Allocator) void {
    const route = auth.routePath(conn.path);
    if (std.mem.eql(u8, route, "/metrics") or std.mem.eql(u8, route, "/v1/metrics")) return status.metrics(srv, conn, a);
    if (std.mem.eql(u8, route, "/v1/load")) return load_metrics.get(srv, conn, a);
    if (route.len == 0 or std.mem.eql(u8, route, "/health")) return status.health(srv, conn, a) catch {};
    if (auth_scope.modelId(route)) |id| return status.model(srv, conn, a, id) catch {};
    if (std.mem.endsWith(u8, route, "/models")) return status.models(srv, conn, a) catch {};
    unknown(conn, a);
}

const auth_scope = @import("auth_scope.zig");

/// A refused route's body is read and dropped, so it cannot reach the next request on this connection.
fn discardBody(conn: *Conn, a: Allocator) void {
    _ = http_body.read(conn, a, http_body.limit) catch {};
}

fn post(srv: *Server, conn: *Conn, a: Allocator) void {
    const route = auth.routePath(conn.path);
    if (cancel_ids.match(route)) |rid| { // an admin action: answered at once, outside admission
        discardBody(conn, a);
        return cancel_ids.post(srv, conn, a, rid);
    }
    if (std.mem.eql(u8, route, flush.path)) { // an admin action outside admission: it waits for requests, holding no slot
        discardBody(conn, a);
        return flush.post(srv, conn, a);
    }
    const is_chat = std.mem.endsWith(u8, route, "/chat/completions");
    if (!is_chat and !std.mem.endsWith(u8, route, "/completions")) {
        discardBody(conn, a);
        return unknown(conn, a);
    }
    const group: api.load_ledger.RouteGroup = .chat_completions;
    const kind: request_gate.RouteKind = .{ .text = true, .embedding = false, .rerank = false, .systemone = false };
    var entered = request_gate.enter(srv, a, conn.key_digest, group, kind);
    defer entered.held.release();
    conn.lease = if (entered.held.lease) |*lease| lease else null; // n choices count each against the caps
    defer conn.lease = null;
    if (entered.refusal) |refusal| return refuse(conn, a, refusal);
    openai.post(srv, conn, a, is_chat);
}

/// A gate refusal's reply, as each check sent it inline: only admission's 429 leaves the body unread.
fn refuse(conn: *Conn, a: Allocator, refusal: request_gate.Refusal) void {
    if (refusal != .overloaded) discardBody(conn, a);
    switch (refusal) {
        .draining => draining(conn),
        .overloaded => |r| overloaded(conn, r),
        .model_kind => |body| conn.sendJson(400, body),
        .waiting => |w| {
            log.line("idle reload failed: {s}", .{w.problem});
            waiting(conn, w.wait);
        },
    }
}

/// 429 with Retry-After in the API's own error shape; the unread body is left behind with the connection.
pub fn overloaded(conn: *Conn, refusal: admission.Refusal) void {
    var buf: [320]u8 = undefined;
    const body = std.fmt.bufPrint(&buf, "{{\"error\": {{\"message\": \"{s}\", \"type\": \"rate_limit_error\", \"param\": null, \"code\": \"{s}\"}}}}", .{ admission.message(refusal.reason), admission.code(refusal.reason) }) catch unreachable;
    conn.close = true;
    conn.startResponse(429, null) catch return;
    conn.addHeader("Content-Type", "application/json") catch return;
    var retry: [16]u8 = undefined;
    conn.addHeader("Retry-After", std.fmt.bufPrint(&retry, "{d}", .{refusal.retry_after_s}) catch unreachable) catch return;
    var len: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{body.len}) catch unreachable) catch return;
    conn.addHeader("Connection", "close") catch return;
    conn.finish(body) catch {};
}

/// Tests only: the gap between a request's count and its drain check, where a stop must still see it counted.
pub var counted_hook: ?*const fn () void = null;

/// Seconds a refused client is told to wait while the server drains for a restart (Retry-After).
pub const retry_after_s = 30;
pub const restarting = wait.restarting.message;

/// A request that arrives while a stop drains: 503, Retry-After, the API's own error shape; the connection closes.
pub fn draining(conn: *Conn) void {
    waiting(conn, wait.restarting);
}

/// A wait's 503 in the route's error shape: the code names why, and the client retries after Retry-After.
pub fn waiting(conn: *Conn, w: wait.Wait) void {
    var buf: [512]u8 = undefined;
    sendDraining(conn, wait.body(&buf, w));
}

/// 503 with Retry-After and Connection: close, `body` as JSON.
pub fn sendDraining(conn: *Conn, body: []const u8) void {
    conn.close = true;
    conn.startResponse(503, null) catch return;
    conn.addHeader("Content-Type", "application/json") catch return;
    conn.addHeader("Retry-After", std.fmt.comptimePrint("{d}", .{retry_after_s})) catch return;
    var len: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{body.len}) catch unreachable) catch return;
    conn.addHeader("Connection", "close") catch return;
    conn.finish(body) catch {};
}
