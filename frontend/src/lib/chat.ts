export interface SchemeMatch {
  scheme_name?: string;
}

export interface SourceLink {
  title: string;
  url: string;
}

export interface Attachment {
  id: string;
  name: string;
  kind: "document" | "audio";
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  attachments?: Attachment[];
  matches?: SchemeMatch[];
  citations?: string[];
  confidence?: number;
  sources?: SourceLink[];
  responseLanguageCode?: string;
}

export interface ChatSession {
  id: string;
  title: string;
  messages?: Message[];
  updatedAt: number;
}

export interface ChatResponse {
  session_id: string;
  answer: string;
  transcribed_text?: string;
  matches?: SchemeMatch[];
  confidence?: number;
  citations?: string[];
  sources?: SourceLink[];
  response_language_code?: string;
}

export type ChatEvent =
  | { type: "transcript" | "chunk"; content: string }
  | { type: "final"; data: ChatResponse }
  | { type: "error"; detail?: string };

export function selectSessionId(history: ChatSession[], preferredId: string | null): string | null {
  if (preferredId && history.some((chat) => chat.id === preferredId)) return preferredId;
  return [...history].sort((a, b) => b.updatedAt - a.updatedAt)[0]?.id ?? null;
}

export function validateDocument(file: { name: string; size: number }, maxBytes = 10 * 1024 * 1024): string | null {
  if (!/\.(pdf|png|jpe?g|webp|bmp|tiff?)$/i.test(file.name)) {
    return "Choose a PDF or an image (PNG, JPEG, WebP, BMP, TIFF).";
  }
  if (file.size === 0) return "The selected file is empty.";
  if (file.size > maxBytes) return `Choose a file smaller than ${Math.floor(maxBytes / 1024 / 1024)} MB.`;
  return null;
}

export function isSafeSourceUrl(value: string): boolean {
  try {
    return ["http:", "https:"].includes(new URL(value).protocol);
  } catch {
    return false;
  }
}

function parseEvent(line: string): ChatEvent {
  const event = JSON.parse(line);
  if (!event || typeof event !== "object") throw new Error("Invalid chat response.");
  if ((event.type === "chunk" || event.type === "transcript") && typeof event.content === "string") return event;
  if (event.type === "final" && event.data && typeof event.data.answer === "string") return event;
  if (event.type === "error") return event;
  throw new Error("Invalid chat response.");
}

/** Decode NDJSON independently of network packet boundaries, including the last unterminated line. */
export async function readChatStream(body: ReadableStream<Uint8Array>, onEvent: (event: ChatEvent) => void, maxBytes = 4 * 1024 * 1024): Promise<void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalReceived = false;
  const consume = (line: string) => {
    if (!line.trim()) return;
    const event = parseEvent(line);
    if (finalReceived) throw new Error("Unexpected data after the completed response.");
    if (event.type === "error") throw new Error(event.detail || "The chat service could not complete this request.");
    finalReceived = event.type === "final";
    onEvent(event);
  };
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      if (buffer.length > maxBytes) throw new Error("The chat response exceeded the supported size.");
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) consume(line);
      if (done) break;
    }
    consume(buffer);
    if (!finalReceived) throw new Error("The response was interrupted. Please try again.");
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
