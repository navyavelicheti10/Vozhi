import test from "node:test";
import assert from "node:assert/strict";
import { isSafeSourceUrl, readChatStream, selectSessionId, validateDocument } from "../src/lib/chat.ts";

function streamFrom(parts) {
  return new ReadableStream({
    start(controller) {
      parts.forEach((part) => controller.enqueue(typeof part === "string" ? new TextEncoder().encode(part) : part));
      controller.close();
    },
  });
}

test("NDJSON preserves Tamil and Hindi when bytes split inside characters and EOF has no newline", async () => {
  const text = JSON.stringify({ type: "transcript", content: "விவசாயி किसान" }) + "\n"
    + JSON.stringify({ type: "chunk", content: "வணக்கம்" }) + "\n"
    + JSON.stringify({ type: "final", data: { session_id: "web-test", answer: "வணக்கம்" } });
  const bytes = new TextEncoder().encode(text);
  const events = [];
  await readChatStream(streamFrom([...bytes].map((byte) => new Uint8Array([byte]))), (event) => events.push(event));
  assert.equal(events[0].content, "விவசாயி किसान");
  assert.equal(events[1].content, "வணக்கம்");
  assert.equal(events[2].data.answer, "வணக்கம்");
});

test("NDJSON handles multiple frames, CRLF, and blank lines in one packet", async () => {
  const events = [];
  await readChatStream(streamFrom(['\r\n{"type":"chunk","content":"hello"}\r\n{"type":"final","data":{"answer":"hello"}}\r\n']), (event) => events.push(event));
  assert.equal(events.length, 2);
});

test("interrupted stream cannot be mistaken for a completed reply", async () => {
  await assert.rejects(readChatStream(streamFrom(['{"type":"chunk","content":"partial"}\n']), () => {}), /interrupted/);
});

test("server error is propagated and reader lock released", async () => {
  const body = streamFrom(['{"type":"error","detail":"Document parsing failed."}\n']);
  await assert.rejects(readChatStream(body, () => {}), /Document parsing failed/);
  assert.equal(body.locked, false);
});

test("malformed and structurally invalid responses fail", async () => {
  for (const text of ["invalid json\n", '{"type":"chunk","content":5}\n', '{"type":"final","data":{}}\n']) {
    await assert.rejects(readChatStream(streamFrom([text]), () => {}));
  }
});

test("duplicate final events fail", async () => {
  const final = '{"type":"final","data":{"answer":"hello"}}\n';
  await assert.rejects(readChatStream(streamFrom([final + final]), () => {}), /after the completed/);
});

test("network stream failures are propagated", async () => {
  const body = new ReadableStream({ start(controller) { controller.error(new Error("connection lost")); } });
  await assert.rejects(readChatStream(body, () => {}), /connection lost/);
});

test("active session is restored even if another session is newer", () => {
  const history = [{ id: "old", updatedAt: 10 }, { id: "new", updatedAt: 20 }];
  assert.equal(selectSessionId(history, "old"), "old");
  assert.equal(selectSessionId(history, "deleted"), "new");
  assert.equal(history[0].id, "old");
  assert.equal(selectSessionId([], "deleted"), null);
});

test("upload checks reject unsupported, empty, and oversized files", () => {
  assert.equal(validateDocument({ name: "document.PDF", size: 2048 }), null);
  assert.match(validateDocument({ name: "document.html", size: 20 }), /PDF or an image/);
  assert.match(validateDocument({ name: "empty.png", size: 0 }), /empty/);
  assert.match(validateDocument({ name: "large.pdf", size: 10 * 1024 * 1024 + 1 }), /smaller/);
});

test("source links allow HTTP(S) and reject scripts and relative URLs", () => {
  assert.equal(isSafeSourceUrl("https://www.myscheme.gov.in/schemes/example"), true);
  for (const url of ["javascript:alert(1)", "data:text/html,test", "/relative", "invalid"]) assert.equal(isSafeSourceUrl(url), false);
});

test("configured NDJSON frame limit rejects oversized server data", async () => {
  const encoded = new TextEncoder().encode(JSON.stringify({ type: "final", data: { answer: "long answer" } }));
  const body = new ReadableStream({ start(controller) { controller.enqueue(encoded); controller.close(); } });
  await assert.rejects(readChatStream(body, () => {}, 10), /exceeded/);
});
