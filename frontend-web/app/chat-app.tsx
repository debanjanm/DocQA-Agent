"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";

import { SourcePicker } from "@/components/source-picker";
import { ConversationHistory } from "@/components/conversation-history";
import { ChatMessages } from "@/components/chat-messages";
import { ChatInput } from "@/components/chat-input";
import {
  createConversation,
  getConversation,
  getKbs,
  getMessages,
  listConversations,
  streamChat,
} from "@/lib/api";
import type { ChatMode, Conversation, Kb, Message } from "@/lib/types";

const AGENT_TYPE = "docqa";
const SOURCE_TYPE = "kb";

export function ChatApp() {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const conversationIdParam = searchParams.get("conversation_id");

  const [kbs, setKbs] = useState<Kb[]>([]);
  const [kbSlug, setKbSlug] = useState<string | null>(null);

  const [activeConversation, setActiveConversation] = useState<Conversation | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);

  const [mode, setMode] = useState<ChatMode>("instant");
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingText, setStreamingText] = useState("");
  const [error, setError] = useState<string | null>(null);

  const bottomRef = useRef<HTMLDivElement | null>(null);
  // Tracks the conversation id whose data is already loaded into local state
  // (set both here and by handleSend) so the URL-driven effect below doesn't
  // redundantly refetch — and race — a conversation handleSend just created
  // and is actively streaming into.
  const loadedConversationIdRef = useRef<number | null>(null);

  const sourceRef = kbSlug;

  // Load KBs once (cached after first load).
  useEffect(() => {
    getKbs()
      .then((loaded) => {
        setKbs(loaded);
        setKbSlug((current) => current ?? loaded[0]?.slug ?? null);
      })
      .catch(() => setError("Couldn't load knowledge bases. Is the backend running on :8000?"));
  }, []);

  // The conversation_id URL param is the single source of truth for the
  // active conversation — reload it (and its messages) whenever it changes,
  // and sync the KB picker to match.
  useEffect(() => {
    let cancelled = false;

    async function sync() {
      if (!conversationIdParam) {
        loadedConversationIdRef.current = null;
        if (cancelled) return;
        setActiveConversation(null);
        setMessages([]);
        return;
      }
      if (loadedConversationIdRef.current === Number(conversationIdParam)) {
        // Already loaded locally — e.g. handleSend just created this
        // conversation and is actively streaming into it. Refetching here
        // would race that in-progress local state.
        return;
      }
      const conv = await getConversation(conversationIdParam);
      if (cancelled) return;
      if (!conv) {
        setActiveConversation(null);
        setMessages([]);
        return;
      }
      setActiveConversation(conv);
      setKbSlug(conv.source_ref);
      const msgs = await getMessages(conv.id);
      if (cancelled) return;
      setMessages(msgs);
      loadedConversationIdRef.current = conv.id;
    }

    sync();
    return () => {
      cancelled = true;
    };
  }, [conversationIdParam]);

  // A conversation stays locked to the KB it started with — switching KBs
  // in the picker starts a fresh chat instead of showing mismatched history.
  useEffect(() => {
    if (!activeConversation || !sourceRef) return;
    if (activeConversation.source_ref !== sourceRef) {
      router.replace(pathname);
    }
  }, [activeConversation, sourceRef, pathname, router]);

  const refreshHistory = useCallback(() => {
    if (!sourceRef) return;
    listConversations(AGENT_TYPE, SOURCE_TYPE, sourceRef)
      .then(setConversations)
      .catch(() => setConversations([]));
  }, [sourceRef]);

  useEffect(() => {
    refreshHistory();
  }, [refreshHistory]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamingText]);

  function goToConversation(id: number | null) {
    router.push(id ? `${pathname}?conversation_id=${id}` : pathname);
  }

  async function handleNewChat() {
    if (!sourceRef) return;
    const conv = await createConversation(AGENT_TYPE, SOURCE_TYPE, sourceRef);
    goToConversation(conv.id);
  }

  async function handleSend(text: string) {
    if (!sourceRef) return;
    setError(null);

    let conv = activeConversation;
    if (!conv) {
      conv = await createConversation(AGENT_TYPE, SOURCE_TYPE, sourceRef);
      setActiveConversation(conv);
      loadedConversationIdRef.current = conv.id;
      router.replace(`${pathname}?conversation_id=${conv.id}`, { scroll: false });
    }

    setMessages((prev) => [
      ...prev,
      { role: "user", content: text, created_at: new Date().toISOString() },
    ]);
    setIsStreaming(true);
    setStreamingText("");

    let finalText = "";
    try {
      for await (const event of streamChat(conv.id, text, mode)) {
        if (event.type === "delta") {
          finalText += event.text;
          setStreamingText(finalText);
        } else {
          setError(event.message);
        }
      }
    } catch {
      setError("The response stream failed partway through.");
    } finally {
      setIsStreaming(false);
    }

    if (finalText) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: finalText, created_at: new Date().toISOString() },
      ]);
    }
    setStreamingText("");
    refreshHistory();
  }

  return (
    <div className="flex h-full">
      <aside className="flex w-72 shrink-0 flex-col gap-4 border-r bg-muted/30 p-4">
        <h1 className="text-sm font-semibold tracking-tight">DocQA Agent</h1>
        <SourcePicker kbs={kbs} selectedKbSlug={kbSlug} onSelectKb={setKbSlug} />
        <ConversationHistory
          conversations={conversations}
          activeConversationId={activeConversation?.id ?? null}
          canStartNewChat={!!sourceRef}
          onNewChat={handleNewChat}
          onSelect={goToConversation}
        />
      </aside>

      <main className="flex min-w-0 flex-1 flex-col">
        <div className="min-h-0 flex-1 overflow-y-auto">
          {error && (
            <p className="mx-auto mt-4 w-full max-w-3xl rounded-md border border-destructive/30 bg-destructive/10 px-4 py-2 text-sm text-destructive">
              {error}
            </p>
          )}
          {messages.length === 0 && !isStreaming ? (
            <p className="mx-auto max-w-3xl px-4 py-6 text-sm text-muted-foreground">
              Start typing to begin a new chat, or pick one from the sidebar.
            </p>
          ) : (
            <ChatMessages messages={messages} streamingText={streamingText} isStreaming={isStreaming} />
          )}
          <div ref={bottomRef} />
        </div>
        <ChatInput disabled={!sourceRef || isStreaming} mode={mode} onModeChange={setMode} onSend={handleSend} />
      </main>
    </div>
  );
}
