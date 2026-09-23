import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import type { Kb } from "@/lib/types";

export function SourcePicker({
  kbs,
  selectedKbSlug,
  onSelectKb,
}: {
  kbs: Kb[];
  selectedKbSlug: string | null;
  onSelectKb: (slug: string) => void;
}) {
  const selected = kbs.find((kb) => kb.slug === selectedKbSlug);
  return (
    <div className="space-y-1.5">
      <p className="text-xs font-medium text-muted-foreground">Knowledge Base</p>
      <Select value={selectedKbSlug ?? undefined} onValueChange={onSelectKb}>
        <SelectTrigger className="w-full">
          <SelectValue placeholder="Choose a knowledge base" />
        </SelectTrigger>
        <SelectContent>
          {kbs.map((kb) => (
            <SelectItem key={kb.slug} value={kb.slug}>
              {kb.name}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {selected && <p className="text-xs text-muted-foreground">{selected.description}</p>}
    </div>
  );
}
