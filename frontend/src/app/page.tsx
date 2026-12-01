"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  Bot,
  FileText,
  Headphones,
  Home,
  Image as ImageIcon,
  Loader2,
  MessageSquare,
  Mic,
  Moon,
  Paperclip,
  Share2,
  ShieldCheck,
  Square,
  Sun,
  Trash2,
  Volume2,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { isSafeSourceUrl, readChatStream, selectSessionId, validateDocument } from "@/lib/chat";
import type { Attachment, ChatSession, Message } from "@/lib/chat";

const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL || "").replace(/\/$/, "");
const WHATSAPP_JOIN_CODE = process.env.NEXT_PUBLIC_WHATSAPP_JOIN_CODE || "";
const WHATSAPP_NUMBER = process.env.NEXT_PUBLIC_WHATSAPP_NUMBER || "";
const ACTIVE_SESSION_KEY = "vozhi-active-session";
const REQUEST_TIMEOUT_MS = Number(process.env.NEXT_PUBLIC_REQUEST_TIMEOUT_MS) || 180_000;
const API_TIMEOUT_MS = Number(process.env.NEXT_PUBLIC_API_TIMEOUT_MS) || 30_000;
const RECORDING_MAX_MS = Number(process.env.NEXT_PUBLIC_RECORDING_MAX_MS) || 120_000;
const MAX_UPLOAD_BYTES = Number(process.env.NEXT_PUBLIC_MAX_UPLOAD_BYTES) || 10 * 1024 * 1024;
const STREAM_MAX_BYTES = Number(process.env.NEXT_PUBLIC_STREAM_MAX_BYTES) || 4 * 1024 * 1024;
const WHATSAPP_BASE_URL = (process.env.NEXT_PUBLIC_WHATSAPP_BASE_URL || "https://wa.me").replace(/\/$/, "");
const INITIAL_ASSISTANT_MESSAGE =
  "Namaskaram! I am Vozhi, India’s Intelligent Benefits Orchestrator. How can I help you discover and unlock government schemes today?";

function apiUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}

function fetchApi(path: string, init: RequestInit = {}, timeoutMs = API_TIMEOUT_MS): Promise<Response> {
  const headers = new Headers(init.headers);
  const timeout = AbortSignal.timeout(timeoutMs);
  return fetch(apiUrl(path), { credentials: "include", ...init, headers, signal: init.signal ? AbortSignal.any([init.signal, timeout]) : timeout });
}

async function responseError(response: Response): Promise<Error> {
  const data = await response.json().catch(() => null);
  return new Error(typeof data?.detail === "string" ? data.detail : `Request failed (${response.status}). Please try again.`);
}

export default function VozhiApp() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [session, setSession] = useState("");
  const [history, setHistory] = useState<ChatSession[]>([]);
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [activeTab, setActiveTab] = useState<"home" | "chat">("home");
  const [uploadedDoc, setUploadedDoc] = useState<File | null>(null);
  const [showWhatsApp, setShowWhatsApp] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [audioLoadingId, setAudioLoadingId] = useState<string | null>(null);
  const [playingMessageId, setPlayingMessageId] = useState<string | null>(null);
  const [notice, setNotice] = useState("");
  const [sessionLoading, setSessionLoading] = useState(true);
  const [rememberProfile, setRememberProfile] = useState(false);
  const [profileSaving, setProfileSaving] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const playbackAudioRef = useRef<HTMLAudioElement | null>(null);
  const playbackUrlRef = useRef<string | null>(null);
  const sessionRef = useRef("");
  const loadRequestIdRef = useRef(0);
  const requestInFlightRef = useRef(false);
  const sessionLoadingRef = useRef(true);
  const profileSavingRef = useRef(false);
  const requestAbortRef = useRef<AbortController | null>(null);
  const recordingTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const playbackRequestRef = useRef(0);
  const recordingActiveRef = useRef(false);
  const recordingRequestRef = useRef(0);
  const mountedRef = useRef(true);

  const buildAttachment = useCallback((file: File, kind: Attachment["kind"]): Attachment => {
    return {
      id: `${kind}-${file.name}-${file.lastModified}`,
      name: file.name,
      kind,
    };
  }, []);

  const createNewSession = useCallback((seedHistory?: ChatSession[]) => {
    const newSessionId = `web-${crypto.randomUUID()}`;
    const initialMsg: Message = {
      id: Date.now().toString(),
      role: "assistant",
      content: INITIAL_ASSISTANT_MESSAGE,
    };

    const newSession: ChatSession = {
      id: newSessionId,
      title: "New Conversation",
      messages: [initialMsg],
      updatedAt: Date.now(),
    };

    setHistory((currentHistory) => {
      const baseHistory = seedHistory ?? currentHistory;
      return [newSession, ...baseHistory.filter((chat) => chat.id !== newSessionId)];
    });
    sessionRef.current = newSessionId;
    setSession(newSessionId);
    setMessages([initialMsg]);
    setActiveTab("chat");
    setUploadedDoc(null);
    setInput("");
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    async function loadData() {
      try {
        const res = await fetchApi("/api/sessions", { signal: controller.signal });
        if (!res.ok) throw new Error("Failed to load sessions");

        const loadedHistory: ChatSession[] = await res.json();
        if (controller.signal.aborted) return;
        setHistory(loadedHistory);
        let preferredId: string | null = null;
        try { preferredId = window.localStorage.getItem(ACTIVE_SESSION_KEY); } catch { /* Storage may be disabled. */ }
        const restoredId = selectSessionId(loadedHistory, preferredId);
        if (restoredId) {
          const detail = await fetchApi(`/api/sessions/${encodeURIComponent(restoredId)}`, { signal: controller.signal });
          if (detail.status === 404) { createNewSession(loadedHistory); return; }
          if (!detail.ok) throw await responseError(detail);
          const data = await detail.json();
          if (controller.signal.aborted) return;
          sessionRef.current = restoredId;
          setSession(restoredId);
          setMessages(data.messages);
          setActiveTab("chat");
        } else {
          createNewSession(loadedHistory);
        }
      } catch {
        if (controller.signal.aborted) return;
        setNotice("Saved conversations could not be loaded. Your saved history has not been deleted.");
        createNewSession([]);
      } finally {
        if (!controller.signal.aborted) {
          sessionLoadingRef.current = false;
          setSessionLoading(false);
        }
      }
    }

    void loadData();
    return () => controller.abort();
  }, [createNewSession]);

  useEffect(() => {
    if (session) {
      try { window.localStorage.setItem(ACTIVE_SESSION_KEY, session); } catch { /* Chat still works without browser storage. */ }
    }
  }, [session]);

  useEffect(() => {
    if (!session) return;
    const controller = new AbortController();
    profileSavingRef.current = true;
    setProfileSaving(true);
    setRememberProfile(false);
    async function loadProfilePreference() {
      try {
        const response = await fetchApi(`/api/sessions/${encodeURIComponent(session)}/profile`, { signal: controller.signal });
        if (response.status === 404) return;
        if (!response.ok) throw await responseError(response);
        const data = await response.json();
        if (!controller.signal.aborted) setRememberProfile(data.enabled === true);
      } catch {
        if (!controller.signal.aborted) setNotice("Remembered eligibility details could not be loaded.");
      } finally {
        if (!controller.signal.aborted) {
          profileSavingRef.current = false;
          setProfileSaving(false);
        }
      }
    }
    void loadProfilePreference();
    return () => controller.abort();
  }, [session]);

  useEffect(() => {
    let storedTheme: string | null = null;
    try { storedTheme = window.localStorage.getItem("vozhi-theme"); } catch { /* Use browser preference. */ }
    const preferredTheme =
      storedTheme === "light" || storedTheme === "dark"
        ? storedTheme
        : window.matchMedia("(prefers-color-scheme: dark)").matches
          ? "dark"
          : "light";
    setTheme(preferredTheme);
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    try { window.localStorage.setItem("vozhi-theme", theme); } catch { /* Theme remains usable. */ }
  }, [theme]);

  useEffect(() => {
    const hasUserMessage = messages.some((message) => message.role === "user");
    if (session && messages.length > 0 && hasUserMessage && !loading) {
      const firstUser = messages.find((message) => message.role === "user");
      const newTitle = firstUser
        ? (() => {
            const titleSource =
              firstUser.content.trim() ||
              firstUser.attachments?.map((attachment) => attachment.name).join(", ") ||
              "New Conversation";
            return titleSource.length > 25 ? `${titleSource.substring(0, 25)}...` : titleSource;
          })()
        : "New Conversation";

      setHistory((prev) =>
        prev.map((chat) =>
          chat.id === session ? { ...chat, updatedAt: Date.now(), title: newTitle, messages } : chat,
        ),
      );
    }
  }, [messages, session, loading]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      recordingActiveRef.current = false;
      recordingRequestRef.current += 1;
      requestAbortRef.current?.abort();
      playbackRequestRef.current += 1;
      if (recordingTimeoutRef.current) clearTimeout(recordingTimeoutRef.current);
      if (mediaRecorderRef.current) {
        mediaRecorderRef.current.onstop = null;
        if (mediaRecorderRef.current.state !== "inactive") mediaRecorderRef.current.stop();
      }
      mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
      playbackAudioRef.current?.pause();
      if (playbackUrlRef.current) {
        URL.revokeObjectURL(playbackUrlRef.current);
      }
    };
  }, []);

  const cleanupPlayback = () => {
    playbackRequestRef.current += 1;
    setAudioLoadingId(null);
    if (playbackAudioRef.current) {
      playbackAudioRef.current.onended = null;
      playbackAudioRef.current.onerror = null;
    }
    playbackAudioRef.current?.pause();
    playbackAudioRef.current = null;
    if (playbackUrlRef.current) {
      URL.revokeObjectURL(playbackUrlRef.current);
      playbackUrlRef.current = null;
    }
    setPlayingMessageId(null);
  };

  const startNewChat = async () => {
    if (requestInFlightRef.current || recordingActiveRef.current || sessionLoadingRef.current || profileSavingRef.current) return;
    cleanupPlayback();
    createNewSession();
  };

  const toggleTheme = () => {
    setTheme((currentTheme) => (currentTheme === "dark" ? "light" : "dark"));
  };

  const loadChat = async (chatId: string) => {
    if (requestInFlightRef.current || recordingActiveRef.current || profileSavingRef.current) return;
    cleanupPlayback();
    sessionLoadingRef.current = true;
    setSessionLoading(true);
    setActiveTab("chat");
    const requestId = ++loadRequestIdRef.current;
    try {
      const res = await fetchApi(`/api/sessions/${encodeURIComponent(chatId)}`);
      if (res.ok) {
        const data = await res.json();
        if (loadRequestIdRef.current !== requestId) return;
        sessionRef.current = chatId;
        setSession(chatId);
        setMessages(data.messages);
        setUploadedDoc(null);
        setInput("");
        return;
      }

      const localChat = history.find((chat) => chat.id === chatId);
      if (localChat?.messages) {
        if (loadRequestIdRef.current !== requestId) return;
        sessionRef.current = chatId;
        setSession(chatId);
        setMessages(localChat.messages);
        setUploadedDoc(null);
        setInput("");
      } else {
        throw await responseError(res);
      }
    } catch (e) {
      setNotice(e instanceof Error ? e.message : "The conversation could not be loaded.");
    } finally {
      if (loadRequestIdRef.current === requestId) {
        sessionLoadingRef.current = false;
        setSessionLoading(false);
      }
    }
  };

  const deleteChat = async (chatId: string) => {
    if (requestInFlightRef.current || recordingActiveRef.current || sessionLoadingRef.current || profileSavingRef.current) return;
    sessionLoadingRef.current = true;
    setSessionLoading(true);
    try {
      const res = await fetchApi(`/api/sessions/${encodeURIComponent(chatId)}`, {
        method: "DELETE",
      });
      const localChat = history.find((chat) => chat.id === chatId);
      const unsavedEmptyChat = localChat?.messages && !localChat.messages.some((message) => message.role === "user");
      if (!res.ok && !(res.status === 404 && unsavedEmptyChat)) {
        throw await responseError(res);
      }

      const remainingChats = history.filter((chat) => chat.id !== chatId);
      setHistory(remainingChats);

      if (session === chatId) {
        if (remainingChats.length > 0) {
          const nextChat = [...remainingChats].sort((a, b) => b.updatedAt - a.updatedAt)[0];
          await loadChat(nextChat.id);
        } else {
          await createNewSession();
        }
      }
    } catch (e) {
      setNotice(e instanceof Error ? e.message : "The conversation could not be deleted.");
    } finally {
      sessionLoadingRef.current = false;
      setSessionLoading(false);
    }
  };

  const toggleProfileMemory = async () => {
    if (!sessionRef.current || requestInFlightRef.current || recordingActiveRef.current || sessionLoadingRef.current || profileSavingRef.current) return;
    profileSavingRef.current = true;
    setProfileSaving(true);
    const enabled = !rememberProfile;
    try {
      const response = await fetchApi(`/api/sessions/${encodeURIComponent(sessionRef.current)}/profile`, enabled ? {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ opt_in: true, profile: {} }),
      } : { method: "DELETE" });
      if (!response.ok) throw await responseError(response);
      setRememberProfile(enabled);
      setNotice(enabled
        ? "Eligibility details you explicitly share can now be remembered for this conversation."
        : "Remembered eligibility details cleared. Your chat messages remain available.");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "The eligibility preference could not be saved.");
    } finally {
      profileSavingRef.current = false;
      setProfileSaving(false);
    }
  };

  const streamChatResponse = async (
    request: RequestInit,
    userMessage: { content: string; attachments?: Attachment[] },
    options?: { replaceUserMessageWithTranscript?: boolean; pendingAssistantText?: string },
  ) => {
    if (!sessionRef.current || requestInFlightRef.current || sessionLoadingRef.current || profileSavingRef.current) return;
    requestInFlightRef.current = true;
    const controller = new AbortController();
    requestAbortRef.current = controller;
    setNotice("");

    const userId = crypto.randomUUID();
    const assistantId = `${userId}-assistant`;
    setMessages((prev) => [
      ...prev,
      {
        id: userId,
        role: "user",
        content: userMessage.content,
        attachments: userMessage.attachments,
      },
      {
        id: assistantId,
        role: "assistant",
        content: options?.pendingAssistantText || "",
      },
    ]);
    setLoading(true);

    try {
      // Chat has a longer timeout than metadata/TTS requests, including document OCR.
      const res = await fetchApi("/chat/stream", { ...request, signal: controller.signal }, REQUEST_TIMEOUT_MS);
      if (!res.ok) throw await responseError(res);
      if (!res.body) throw new Error("Streaming body unavailable");

      let firstChunk = true;
      await readChatStream(res.body, (event) => {
        if (event.type === "transcript" && options?.replaceUserMessageWithTranscript) {
          setMessages((prev) => prev.map((message) => message.id === userId
            ? { ...message, content: event.content || "Voice note" } : message));
        }
        if (event.type === "chunk") {
          const replacePending = firstChunk;
          firstChunk = false;
          setMessages((prev) => prev.map((message) => message.id === assistantId
            ? { ...message, content: `${replacePending ? "" : message.content}${event.content}` } : message));
        }
        if (event.type === "final") {
          const data = event.data;
          setMessages((prev) => prev.map((message) => {
            if (message.id === userId && data.transcribed_text && options?.replaceUserMessageWithTranscript) {
              return { ...message, content: data.transcribed_text };
            }
            if (message.id === assistantId) return {
              ...message,
              content: data.answer,
              matches: data.matches,
              confidence: data.confidence,
              citations: data.citations || [],
              sources: (data.sources || []).filter((source) => isSafeSourceUrl(source.url)),
              responseLanguageCode: data.response_language_code || "en-IN",
            };
            return message;
          }));
        }
      }, STREAM_MAX_BYTES);
      // The server persists completed turns. Never overwrite them with browser snapshots.
      try {
        const historyResponse = await fetchApi("/api/sessions");
        if (!historyResponse.ok) throw await responseError(historyResponse);
        setHistory(await historyResponse.json());
      } catch {
        setNotice("The reply completed, but saved history could not be refreshed.");
      }
    } catch (error) {
      if (!mountedRef.current) return;
      const detail = controller.signal.aborted
        ? "Request cancelled. Check your saved conversation before retrying, as the server may still complete it."
        : error instanceof DOMException && error.name === "TimeoutError"
        ? "The request timed out. Check your saved conversation before retrying."
        : error instanceof Error ? error.message : "The request could not be completed.";
      setMessages((prev) =>
        prev.map((message) =>
          message.id === assistantId
            ? {
                ...message,
                content: detail,
              }
            : message,
        ),
      );
    } finally {
      requestAbortRef.current = null;
      requestInFlightRef.current = false;
      setLoading(false);
      setUploadedDoc(null);
    }
  };

  const handleSend = async () => {
    if (requestInFlightRef.current || loading || recordingActiveRef.current || sessionLoadingRef.current || profileSavingRef.current) return;
    if (!input.trim() && !uploadedDoc) return;
    if (!session) return;

    const trimmedInput = input.trim();
    setInput("");

    if (uploadedDoc) {
      const formData = new FormData();
      formData.append("session_id", sessionRef.current);
      formData.append("query", trimmedInput);
      formData.append("file", uploadedDoc);
      await streamChatResponse(
        {
          method: "POST",
          body: formData,
        },
        {
          content: trimmedInput,
          attachments: [buildAttachment(uploadedDoc, "document")],
        },
        { pendingAssistantText: "Processing your uploaded document..." },
      );
      return;
    }

    await streamChatResponse(
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: trimmedInput, session_id: sessionRef.current }),
      },
      { content: trimmedInput },
    );
  };

  const handleToggleRecording = async () => {
    if (requestInFlightRef.current || loading || sessionLoadingRef.current || profileSavingRef.current || !session) return;

    if (recordingActiveRef.current) {
      if (mediaRecorderRef.current?.state === "recording") {
        mediaRecorderRef.current.stop();
      } else {
        recordingRequestRef.current += 1;
        recordingActiveRef.current = false;
        setIsRecording(false);
      }
      if (recordingTimeoutRef.current) clearTimeout(recordingTimeoutRef.current);
      return;
    }

    recordingActiveRef.current = true;
    const recordingRequest = ++recordingRequestRef.current;
    setIsRecording(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!mountedRef.current || recordingRequestRef.current !== recordingRequest) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      mediaStreamRef.current = stream;
      audioChunksRef.current = [];

      const mimeType = ["audio/webm", "audio/mp4", "audio/ogg"].find((type) => MediaRecorder.isTypeSupported(type));
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        recordingActiveRef.current = false;
        if (recordingTimeoutRef.current) clearTimeout(recordingTimeoutRef.current);
        setIsRecording(false);
        const audioBlob = new Blob(audioChunksRef.current, { type: recorder.mimeType || "audio/webm" });
        const extension = recorder.mimeType.includes("mp4") ? "m4a" : recorder.mimeType.includes("ogg") ? "ogg" : "webm";
        const audioFile = new File([audioBlob], `voice-note.${extension}`, {
          type: recorder.mimeType || "audio/webm",
        });
        mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
        mediaStreamRef.current = null;
        audioChunksRef.current = [];
        if (!audioFile.size) { setNotice("The recording was empty. Please record again."); return; }
        if (audioFile.size > MAX_UPLOAD_BYTES) { setNotice("The recording exceeded the upload limit. Please make a shorter recording."); return; }

        const formData = new FormData();
        formData.append("session_id", sessionRef.current);
        formData.append("audio_file", audioFile);
        const attachments: Attachment[] = [buildAttachment(audioFile, "audio")];
        if (uploadedDoc) {
          formData.append("file", uploadedDoc);
          attachments.unshift(buildAttachment(uploadedDoc, "document"));
        }
        void streamChatResponse(
          {
            method: "POST",
            body: formData,
          },
          {
            content: "Transcribing your voice note...",
            attachments,
          },
          {
            replaceUserMessageWithTranscript: true,
            pendingAssistantText: uploadedDoc
              ? "Processing your document and transcribing your voice query..."
              : "Transcribing your voice note...",
          },
        );
      };

      recorder.start();
      recordingTimeoutRef.current = setTimeout(() => {
        if (recorder.state !== "inactive") recorder.stop();
      }, RECORDING_MAX_MS);
      setIsRecording(true);
    } catch {
      if (recordingRequestRef.current !== recordingRequest) return;
      recordingActiveRef.current = false;
      mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
      setIsRecording(false);
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-assistant-error`,
          role: "assistant",
          content: "Microphone access failed. Please allow mic access and try again, or send the query as text.",
        },
      ]);
    }
  };

  const handlePlayMessage = async (messageId: string, text: string, responseLanguageCode: string = "en-IN") => {
    if (!text.trim()) return;

    if (playingMessageId === messageId) {
      cleanupPlayback();
      return;
    }

    cleanupPlayback();
    const playbackRequest = playbackRequestRef.current;
    setAudioLoadingId(messageId);

    try {
      const res = await fetchApi("/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          language_code: responseLanguageCode,
        }),
      });
      if (!res.ok) {
        throw new Error("TTS generation failed");
      }

      const audioBlob = await res.blob();
      if (playbackRequestRef.current !== playbackRequest) return;
      const objectUrl = URL.createObjectURL(audioBlob);
      const audio = new Audio(objectUrl);
      playbackUrlRef.current = objectUrl;
      playbackAudioRef.current = audio;
      setPlayingMessageId(messageId);
      audio.onended = cleanupPlayback;
      audio.onerror = cleanupPlayback;
      await audio.play();
    } catch {
      if (playbackRequestRef.current !== playbackRequest) return;
      cleanupPlayback();
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-tts-error`,
          role: "assistant",
          content: "Audio playback failed. Please try the speaker button again.",
        },
      ]);
    } finally {
      if (playbackRequestRef.current === playbackRequest) setAudioLoadingId(null);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void handleSend();
    }
  };

  const sortedHistory = [...history].sort((a, b) => b.updatedAt - a.updatedAt);

  return (
    <div className="flex h-screen w-full overflow-hidden bg-white font-sans text-zinc-900 dark:bg-zinc-950 dark:text-zinc-100">
      <aside className="hidden w-64 shrink-0 flex-col border-r border-zinc-200 bg-[#f9f9f9] dark:border-zinc-800 dark:bg-zinc-900 md:flex">
        <div className="flex items-center justify-between border-b border-zinc-200 px-6 py-5 dark:border-zinc-800">
          <h1 className="flex items-center gap-2 font-sans text-xl font-bold tracking-tight text-zinc-900 dark:text-zinc-100">
            <ShieldCheck className="h-5 w-5 text-zinc-800 dark:text-zinc-100" />
            vozhi
          </h1>
        </div>

        <div className="flex-1 space-y-8 overflow-y-auto px-3 py-4">
          <div className="space-y-1">
            <button
              onClick={() => setActiveTab("home")}
              className={`flex w-full items-center gap-3 rounded-md px-3 py-2 text-left text-sm font-medium transition-colors ${
                activeTab === "home"
                  ? "bg-zinc-200/60 text-zinc-900 dark:bg-zinc-800 dark:text-zinc-100"
                  : "text-zinc-600 hover:bg-zinc-200/50 dark:text-zinc-400 dark:hover:bg-zinc-800/70"
              }`}
            >
              <Home className="h-4 w-4" /> Home
            </button>
          </div>

          <div className="flex min-h-0 flex-1 flex-col">
            <h3 className="px-3 pb-2 text-[11px] font-medium uppercase tracking-widest text-zinc-500 dark:text-zinc-400">
              Recent Chats
            </h3>
            <div className="custom-scrollbar mt-1 flex-1 space-y-1 overflow-y-auto pb-4">
              {sortedHistory.map((chat) => (
                <div
                  key={chat.id}
                  className={`group flex items-center gap-1 rounded-md transition-colors ${
                    session === chat.id && activeTab === "chat"
                      ? "bg-zinc-200/60 dark:bg-zinc-800"
                      : "hover:bg-zinc-200/50 dark:hover:bg-zinc-800/70"
                  }`}
                >
                  <button
                    onClick={() => void loadChat(chat.id)}
                    disabled={loading || isRecording || sessionLoading || profileSaving}
                    className={`flex min-w-0 flex-1 items-center gap-3 px-3 py-2 text-left text-sm font-medium ${
                      session === chat.id && activeTab === "chat"
                        ? "text-zinc-900 dark:text-zinc-100"
                        : "text-zinc-600 dark:text-zinc-400"
                    }`}
                  >
                    <MessageSquare className="h-4 w-4 shrink-0" />
                    <span className="truncate">{chat.title}</span>
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete ${chat.title}`}
                    disabled={loading || isRecording || sessionLoading || profileSaving}
                    onClick={(e) => {
                      e.stopPropagation();
                      void deleteChat(chat.id);
                    }}
                    className="mr-2 flex h-8 w-8 shrink-0 items-center justify-center rounded-md text-zinc-400 opacity-0 transition hover:bg-white hover:text-red-600 group-hover:opacity-100 dark:hover:bg-zinc-700"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              ))}
              {history.length === 0 && (
                <div className="px-3 py-2 text-xs leading-relaxed text-zinc-400 dark:text-zinc-500">
                  No chats available. Click create new chat to start exploring about the
                  schemes.
                </div>
              )}
            </div>
          </div>
        </div>
      </aside>

      <main className="relative grid h-screen min-w-0 flex-1 grid-rows-[auto_1fr] bg-white dark:bg-zinc-950">
        <header className="z-10 flex items-center justify-between border-b border-zinc-100 bg-white px-8 py-5 dark:border-zinc-800 dark:bg-zinc-950">
          <div>
            <h2 className="text-xl font-semibold tracking-tight text-zinc-800 dark:text-zinc-100">
              {activeTab === "home" ? "Welcome Home" : "Vozhi Assistant"}
            </h2>
            <p className="mt-0.5 text-sm text-zinc-500 dark:text-zinc-400">
              {activeTab === "home"
                ? "Overview of indexed schemes and assistant capabilities."
                : "Explore scheme evidence, ask document questions, and chat in supported languages."}
            </p>
            {notice && <p role="status" className="mt-2 max-w-xl text-sm text-amber-700 dark:text-amber-300">{notice}</p>}
            {sessionLoading && <p role="status" className="mt-1 text-xs text-zinc-500">Loading conversation...</p>}
          </div>
          <div className="flex gap-3">
            <Button
              variant="outline"
              onClick={() => setShowWhatsApp(true)}
              className="flex h-9 items-center gap-2 rounded-lg text-sm font-medium shadow-sm dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100 dark:hover:bg-zinc-800"
            >
              <Share2 className="h-4 w-4" /> Try WhatsApp
            </Button>
            <Button
              variant="outline"
              onClick={() => void startNewChat()}
              disabled={loading || isRecording || sessionLoading || profileSaving}
              className="flex h-9 items-center gap-2 rounded-lg text-sm font-medium shadow-sm dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100 dark:hover:bg-zinc-800"
            >
              + New Chat
            </Button>
            <Button
              variant="ghost"
              onClick={toggleTheme}
              size="icon"
              className="h-9 w-9 rounded-lg text-zinc-500 hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-800"
            >
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </Button>
          </div>
        </header>

        {activeTab === "home" ? (
          <div className="h-full w-full overflow-y-auto p-8 sm:p-12">
            <div className="mx-auto max-w-4xl space-y-8">
              <div className="rounded-3xl bg-gradient-to-br from-zinc-900 to-zinc-800 p-10 text-white shadow-xl">
                <h1 className="mb-3 text-3xl font-bold tracking-tight">Welcome to Vozhi.</h1>
                <p className="mb-8 max-w-2xl text-lg leading-relaxed text-zinc-300">
                  Explore government schemes using text, voice, and documents. Check the
                  available evidence and official sources before applying.
                </p>
                <div className="flex gap-4">
                  <Button
                    onClick={() => void startNewChat()}
                    disabled={loading || isRecording || sessionLoading || profileSaving}
                    className="h-11 rounded-xl border-0 bg-white px-6 font-medium text-zinc-900 shadow-sm hover:bg-zinc-100"
                  >
                    <MessageSquare className="mr-2 h-4 w-4" /> Create New Chat
                  </Button>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
                <div className="rounded-2xl border border-zinc-200 bg-white p-6 shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
                  <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl bg-blue-50">
                    <FileText className="h-5 w-5 text-blue-600" />
                  </div>
                  <h3 className="mb-2 font-bold tracking-tight text-zinc-800 dark:text-zinc-100">
                    Scheme Discovery
                  </h3>
                  <p className="text-sm leading-relaxed text-zinc-500 dark:text-zinc-400">
                    Search available scheme records and review benefits, eligibility
                    information, and source links for the relevant results.
                  </p>
                </div>

                <div className="rounded-2xl border border-zinc-200 bg-white p-6 shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
                  <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl bg-purple-50">
                    <Headphones className="h-5 w-5 text-purple-600" />
                  </div>
                  <h3 className="mb-2 font-bold tracking-tight text-zinc-800 dark:text-zinc-100">
                    Omnichannel Voice
                  </h3>
                  <p className="text-sm leading-relaxed text-zinc-500 dark:text-zinc-400">
                    Integrated with Sarvam AI for speech-to-text and audio playback,
                    with optional WhatsApp delivery for mobile-first access.
                  </p>
                </div>

                <div className="rounded-2xl border border-zinc-200 bg-white p-6 shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
                  <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl bg-green-50">
                    <ImageIcon className="h-5 w-5 text-green-600" />
                  </div>
                  <h3 className="mb-2 font-bold tracking-tight text-zinc-800 dark:text-zinc-100">
                    Document Intelligence
                  </h3>
                  <p className="text-sm leading-relaxed text-zinc-500 dark:text-zinc-400">
                    Ask questions about a PDF or image using text extraction and OCR.
                    Share only the information needed for your question.
                  </p>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <>
            <div className="custom-scrollbar h-full w-full overflow-y-auto px-4 pb-40 pt-8 sm:px-8">
              <div className="mx-auto max-w-[760px] space-y-8 pb-10">
                {messages.map((message) => (
                  <div key={message.id} className="flex w-full">
                    {message.role === "assistant" ? (
                      <div className="flex w-full flex-col">
                        <div className="mb-2 flex items-center gap-2 text-[13px] font-medium text-zinc-500 dark:text-zinc-400">
                          <Bot className="h-4 w-4 text-zinc-600 dark:text-zinc-300" />
                          <span>Vozhi Assistant</span>
                          {!!message.content.trim() && (
                            <button
                              type="button"
                              onClick={() =>
                                void handlePlayMessage(
                                  message.id,
                                  message.content,
                                  message.responseLanguageCode || "en-IN",
                                )
                              }
                              className="ml-2 flex items-center gap-1 rounded-full border border-zinc-200 px-2 py-0.5 text-[11px] text-zinc-500 transition hover:bg-zinc-100 hover:text-zinc-700 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
                            >
                              {audioLoadingId === message.id ? (
                                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                              ) : (
                                <Volume2 className="h-3.5 w-3.5" />
                              )}
                              <span>{playingMessageId === message.id ? "Stop Audio" : "Listen"}</span>
                            </button>
                          )}
                        </div>
                        <div className="prose prose-sm ml-6 max-w-none whitespace-pre-wrap font-sans leading-relaxed text-zinc-800 dark:text-zinc-100">
                          {message.content}
                        </div>
                        {message.sources && message.sources.length > 0 && (
                          <div className="ml-6 mt-4 space-y-2">
                            <p className="text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
                              Official Links
                            </p>
                            {message.sources.filter((source) => isSafeSourceUrl(source.url)).slice(0, 3).map((source, index) => (
                              <a
                                key={`${source.url}-${index}`}
                                href={source.url}
                                target="_blank"
                                rel="noreferrer"
                                className="block max-w-fit rounded-md border border-blue-200 bg-blue-50 px-3 py-2 text-sm text-blue-700 transition hover:bg-blue-100 dark:border-blue-900 dark:bg-blue-950/40 dark:text-blue-300 dark:hover:bg-blue-950/70"
                              >
                                {index + 1}. {source.title}
                              </a>
                            ))}
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="flex w-full justify-end">
                        <div className="max-w-[80%] rounded-2xl rounded-br-sm bg-[#f0f0f0] px-4 py-2.5 text-[14.5px] leading-relaxed text-zinc-800 shadow-sm dark:bg-zinc-800 dark:text-zinc-100">
                          {message.attachments && message.attachments.length > 0 && (
                            <div className="mb-2 flex flex-wrap gap-2">
                              {message.attachments.map((attachment) => (
                                <span
                                  key={attachment.id}
                                  className="inline-flex items-center gap-1.5 rounded-full border border-zinc-300 bg-white/75 px-2.5 py-1 text-[11px] font-medium text-zinc-700 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
                                >
                                  {attachment.kind === "audio" ? (
                                    <Headphones className="h-3.5 w-3.5 text-emerald-600" />
                                  ) : (
                                    <FileText className="h-3.5 w-3.5 text-blue-600" />
                                  )}
                                  {attachment.name}
                                </span>
                              ))}
                            </div>
                          )}
                          {message.content.trim() && <p className="whitespace-pre-wrap">{message.content}</p>}
                        </div>
                      </div>
                    )}
                  </div>
                ))}

                {loading && (
                  <div className="flex justify-start gap-4">
                    <div className="flex w-full flex-col">
                      <div className="mb-2 flex items-center gap-2 text-[13px] font-medium text-zinc-500 dark:text-zinc-400">
                        <Bot className="h-4 w-4 animate-pulse text-zinc-600 dark:text-zinc-300" />
                        <span>Vozhi is thinking...</span>
                      </div>
                      <div className="ml-6 py-2">
                        <Loader2 className="h-5 w-5 animate-spin text-zinc-300 dark:text-zinc-600" />
                      </div>
                    </div>
                  </div>
                )}
                <div ref={messagesEndRef} />
              </div>
            </div>

            <div className="pointer-events-none absolute bottom-6 left-0 z-20 flex w-full justify-center px-4">
              <div className="pointer-events-auto flex min-h-[56px] w-full max-w-[760px] flex-col items-center rounded-2xl border border-zinc-200 bg-white shadow-lg ring-1 ring-zinc-100 dark:border-zinc-800 dark:bg-zinc-900 dark:ring-zinc-800">
                {uploadedDoc && (
                  <div className="flex w-full items-center justify-between border-b border-zinc-100 px-4 pb-1 pt-3 dark:border-zinc-800">
                    <div className="flex items-center gap-2">
                      <span className="flex items-center gap-1.5 rounded-md bg-zinc-100 px-2 py-1 text-xs font-semibold text-zinc-600 dark:bg-zinc-800 dark:text-zinc-200">
                        <FileText className="h-3.5 w-3.5 text-blue-600" /> {uploadedDoc.name}
                      </span>
                      <span className="text-[11px] font-medium uppercase tracking-widest text-emerald-600 dark:text-emerald-400">
                        {loading ? "Processing" : "Attached"}
                      </span>
                    </div>
                    <button
                      onClick={() => setUploadedDoc(null)}
                      disabled={loading}
                      className="text-[11px] font-semibold uppercase tracking-widest text-red-500 hover:text-red-700"
                    >
                      Remove
                    </button>
                  </div>
                )}

                <div className="relative flex w-full items-end gap-2 p-2">
                  <div className="flex shrink-0 pb-1 pl-1">
                    <Button
                      variant="ghost"
                      size="icon"
                      className="relative h-8 w-8 rounded-full text-zinc-400 hover:bg-zinc-100 hover:text-zinc-600 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
                      disabled={loading || isRecording || sessionLoading || profileSaving}
                    >
                      <input
                        type="file"
                        aria-label="Attach a PDF or image"
                        accept=".pdf,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
                        disabled={loading || isRecording || sessionLoading || profileSaving}
                        className="absolute inset-0 cursor-pointer opacity-0"
                        onChange={(e) => {
                          const file = e.target.files?.[0];
                          if (file) {
                            const error = validateDocument(file, MAX_UPLOAD_BYTES);
                            setNotice(error || "");
                            if (!error) setUploadedDoc(file);
                          }
                          e.target.value = "";
                        }}
                      />
                      <Paperclip className="h-4 w-4" />
                    </Button>
                  </div>

                  <Textarea
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleKeyDown}
                    placeholder="Ask about a scheme or attach a document..."
                    aria-label="Your question"
                    disabled={loading || isRecording || sessionLoading || profileSaving}
                    className="min-h-[40px] max-h-[160px] w-full flex-1 resize-none border-0 bg-transparent px-0 py-2.5 text-[14px] text-zinc-800 shadow-none placeholder:text-zinc-400 focus:outline-none focus:ring-0 focus-visible:ring-0 dark:text-zinc-100 dark:placeholder:text-zinc-500"
                    rows={1}
                  />

                  <div className="flex shrink-0 items-center gap-2 pb-1 pr-1">
                    <Button
                      onClick={() => void handleToggleRecording()}
                      disabled={loading || sessionLoading || profileSaving || !session}
                      aria-label={isRecording ? "Stop recording" : "Record a voice question"}
                      size="icon"
                      variant="ghost"
                      className={`h-8 w-8 rounded-full transition-all ${
                        isRecording
                          ? "bg-red-100 text-red-600 hover:bg-red-200 dark:bg-red-950 dark:text-red-300 dark:hover:bg-red-900"
                          : "text-zinc-500 hover:bg-zinc-100 hover:text-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
                      }`}
                    >
                      {isRecording ? <Square className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
                    </Button>
                    <Button
                      onClick={() => loading ? requestAbortRef.current?.abort() : void handleSend()}
                      disabled={!loading && (isRecording || sessionLoading || profileSaving || !session || (!input.trim() && !uploadedDoc))}
                      aria-label={loading ? "Cancel request" : "Send question"}
                      size="icon"
                      className="h-8 w-8 rounded-full bg-zinc-600 text-white transition-all hover:bg-zinc-800 disabled:opacity-30 disabled:hover:bg-zinc-600 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-300"
                    >
                      {loading ? <Square className="h-4 w-4" /> : <ArrowUp className="h-4 w-4" />}
                    </Button>
                  </div>
                </div>
                <div className="w-full border-t border-zinc-100 px-4 py-2 text-xs text-zinc-600 dark:border-zinc-800 dark:text-zinc-300">
                  <label className="inline-flex cursor-pointer items-center gap-2" title="Store only eligibility details you share for this conversation. Clearing does not delete chat messages.">
                    <input type="checkbox" checked={rememberProfile}
                      disabled={loading || isRecording || sessionLoading || profileSaving || !session}
                      aria-describedby="profile-memory-help" aria-busy={profileSaving}
                      onChange={() => void toggleProfileMemory()} />
                    Remember eligibility details
                    {profileSaving && <Loader2 className="h-3 w-3 animate-spin" aria-label="Loading preference" />}
                  </label>
                  <p id="profile-memory-help" className="mt-1 text-[11px] text-zinc-500 dark:text-zinc-400">
                    Store details you share for this conversation. Uncheck to clear; chat messages remain.
                  </p>
                </div>
              </div>
            </div>
          </>
        )}
      </main>

      <Dialog open={showWhatsApp} onOpenChange={setShowWhatsApp}>
        <DialogContent className="max-w-sm overflow-hidden border-zinc-200 bg-white p-0 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-100">
          <DialogHeader>
            <div className="border-b border-zinc-200 bg-gradient-to-r from-emerald-50 via-white to-zinc-50 px-5 py-4 dark:border-zinc-800 dark:from-emerald-950/40 dark:via-zinc-900 dark:to-zinc-900">
              <div className="flex items-center gap-3">
                <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-emerald-600 text-white shadow-sm shadow-emerald-600/20">
                  <Share2 className="h-5 w-5" />
                </div>
                <div>
                  <DialogTitle className="text-left text-lg font-semibold tracking-tight text-zinc-900 dark:text-zinc-50">
                    Try Vozhi on WhatsApp
                  </DialogTitle>
                  <DialogDescription className="mt-1 text-left text-sm leading-relaxed text-zinc-600 dark:text-zinc-300">
                    Open WhatsApp using the configured number and join code.
                  </DialogDescription>
                </div>
              </div>
            </div>
          </DialogHeader>
          <div className="space-y-4 px-5 py-5">
            {WHATSAPP_NUMBER ? (
              <a className="block rounded-2xl bg-emerald-600 p-3 text-center font-medium text-white hover:bg-emerald-700"
                href={`${WHATSAPP_BASE_URL}/${WHATSAPP_NUMBER.replace(/\D/g, "")}?text=${encodeURIComponent(WHATSAPP_JOIN_CODE)}`}
                target="_blank" rel="noreferrer">Open WhatsApp</a>
            ) : <p className="text-sm text-zinc-600 dark:text-zinc-300">WhatsApp access is not configured for this installation.</p>}

            <div className="grid gap-3">
              <div className="rounded-2xl border border-zinc-200 bg-zinc-50 p-3 dark:border-zinc-800 dark:bg-zinc-950/60">
                <p className="text-[10px] font-semibold uppercase tracking-[0.22em] text-zinc-500 dark:text-zinc-400">
                  WhatsApp Number
                </p>
                <p className="mt-1 select-all font-mono text-sm text-zinc-900 dark:text-zinc-100">
                  {WHATSAPP_NUMBER || "Unavailable"}
                </p>
              </div>
              <div className="rounded-2xl border border-emerald-200 bg-emerald-50 p-3 dark:border-emerald-900/70 dark:bg-emerald-950/20">
                <p className="text-[10px] font-semibold uppercase tracking-[0.22em] text-emerald-700 dark:text-emerald-300">
                  Join Code
                </p>
                <p className="mt-1 select-all font-mono text-sm text-emerald-900 dark:text-emerald-100">
                  {WHATSAPP_JOIN_CODE || "No join code required"}
                </p>
              </div>
              <div className="rounded-2xl border border-zinc-200 bg-zinc-50 p-3 text-sm leading-relaxed text-zinc-600 dark:border-zinc-800 dark:bg-zinc-950/60 dark:text-zinc-300">
                If a join code is provided, send it first, then start chatting with Vozhi.
              </div>
            </div>
          </div>
          <div className="flex justify-end border-t border-zinc-200 px-5 py-3 dark:border-zinc-800">
            <Button
              onClick={() => setShowWhatsApp(false)}
              className="bg-zinc-900 text-white hover:bg-zinc-800 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-300"
            >
              Done
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
