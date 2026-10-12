"use client";

import { SendHorizontal } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import type { ChatMode } from "@/lib/types";

const MODES: { value: ChatMode; label: string; hint: string }[] = [
  { value: "instant", label: "Instant", hint: "Fast: one search, concise answer" },
  { value: "deep", label: "Deep", hint: "Slower: breaks the question down, searches more, cross-checks citations" },
];

export function ChatInput({
  disabled,
  mode,
  onModeChange,
  onSend,
}: {
  disabled: boolean;
  mode: ChatMode;
  onModeChange: (mode: ChatMode) => void;
  onSend: (message: string) => void;
}) {
  const [value, setValue] = useState("");

  function submit() {
    const trimmed = value.trim();
    if (!trimmed || disabled) return;
    onSend(trimmed);
    setValue("");
  }

  return (
    <div className="mx-auto w-full max-w-3xl px-4 pb-4">
      <div className="mb-2 flex gap-1" role="group" aria-label="Thinking mode">
        {MODES.map((m) => (
          <Button
            key={m.value}
            size="sm"
            variant={mode === m.value ? "default" : "outline"}
            title={m.hint}
            aria-pressed={mode === m.value}
            onClick={() => onModeChange(m.value)}
          >
            {m.label}
          </Button>
        ))}
      </div>
      <div className="flex items-end gap-2">
      <Textarea
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            submit();
          }
        }}
        placeholder="Ask something about this knowledge base..."
        disabled={disabled}
        rows={1}
        className="max-h-40 min-h-11 resize-none"
      />
      <Button size="icon" onClick={submit} disabled={disabled || !value.trim()} aria-label="Send message">
        <SendHorizontal className="h-4 w-4" />
      </Button>
      </div>
    </div>
  );
}
