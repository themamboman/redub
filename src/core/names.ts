/**
 * Character/place names in the English dub: Latin letters only, glossary first,
 * Cantonese romanization for anything new.
 */

import type { Glossary } from '../schema/config.js';

/** CJK Unified Ideographs plus compatibility ideographs. */
export const CJK_RE = /[\u3400-\u9FFF\uF900-\uFAFF]/u;

export function containsCjk(text: string): boolean {
  return CJK_RE.test(text);
}

export type NameKind = 'character' | 'place' | 'term';

export interface FoundName {
  source: string;
  latin: string;
  kind: NameKind;
  inGlossary: boolean;
  seenIn: number[];
}

export interface NameSuggestionFile {
  generatedAt: string;
  project?: string;
  names: FoundName[];
}

function flattenEntries(
  entries: Record<string, unknown>,
): Array<{ source: string; latin: string }> {
  const out: Array<{ source: string; latin: string }> = [];
  for (const [k, v] of Object.entries(entries)) {
    if (k.startsWith('$')) continue;
    if (typeof v === 'string') {
      out.push({ source: k, latin: v });
      continue;
    }
    if (v && typeof v === 'object') {
      const o = v as { en?: string; zh?: string };
      const latin = (o.en ?? k).trim();
      const source = (o.zh ?? k).trim();
      if (source && latin) out.push({ source, latin });
    }
  }
  return out;
}

/** Source-language spelling -> required Latin rendering. */
export function glossaryLatinMap(glossary: Glossary): Map<string, string> {
  const map = new Map<string, string>();
  for (const bucket of [glossary.characters, glossary.places, glossary.techniques, glossary.terms]) {
    for (const { source, latin } of flattenEntries(bucket as Record<string, unknown>)) {
      map.set(source, latin);
    }
  }
  return map;
}

export function kindForGlossaryKey(glossary: Glossary, source: string): NameKind {
  const inChars = flattenEntries(glossary.characters as Record<string, unknown>).some(
    (e) => e.source === source,
  );
  if (inChars) return 'character';
  const inPlaces = flattenEntries(glossary.places as Record<string, unknown>).some(
    (e) => e.source === source,
  );
  if (inPlaces) return 'place';
  return 'term';
}

export function parseNameKind(raw: string | undefined): NameKind {
  const v = (raw ?? '').trim().toLowerCase();
  if (v === 'place' || v === 'location') return 'place';
  if (v === 'term' || v === 'title' || v === 'technique') return 'term';
  return 'character';
}

/** Names whose source spelling appears in this line's original text. */
export function requiredNamesForLine(textOriginal: string, names: FoundName[]): FoundName[] {
  const hits: FoundName[] = [];
  const seen = new Set<string>();
  const sorted = [...names].sort((a, b) => b.source.length - a.source.length);
  for (const n of sorted) {
    if (!n.source || !textOriginal.includes(n.source)) continue;
    const key = `${n.source}\0${n.latin}`;
    if (seen.has(key)) continue;
    seen.add(key);
    hits.push(n);
  }
  return hits;
}

/** Suggested/glossary Latin forms that are missing from text_en. */
export function missingVerbatimNames(textEn: string, required: FoundName[]): FoundName[] {
  return required.filter((n) => n.latin.trim() !== '' && !textEn.includes(n.latin));
}

/** Glossary entries plus suggestions, glossary Latin winning on conflict. */
export function nameCatalog(glossary: Glossary, suggestions: FoundName[]): FoundName[] {
  const fromGlossary: FoundName[] = [...glossaryLatinMap(glossary)].map(([source, latin]) => ({
    source,
    latin,
    kind: kindForGlossaryKey(glossary, source),
    inGlossary: true,
    seenIn: [],
  }));
  return mergeFoundNames(
    fromGlossary,
    suggestions.flatMap((n) =>
      n.seenIn.length ? n.seenIn.map((id) => ({ ...n, id })) : [{ ...n }],
    ),
    glossary,
  );
}
export function mergeFoundNames(
  existing: FoundName[],
  incoming: Array<{ source: string; latin: string; kind?: string; id?: number }>,
  glossary: Glossary,
): FoundName[] {
  const known = glossaryLatinMap(glossary);
  const bySource = new Map<string, FoundName>();
  for (const n of existing) bySource.set(n.source, { ...n, seenIn: [...n.seenIn] });

  for (const hit of incoming) {
    const source = hit.source.trim();
    const latin = hit.latin.trim();
    if (!source || !latin) continue;
    const prev = bySource.get(source);
    const id = hit.id;
    if (prev) {
      if (id !== undefined && !prev.seenIn.includes(id)) prev.seenIn.push(id);
      if (!prev.latin) prev.latin = latin;
      continue;
    }
    bySource.set(source, {
      source,
      latin,
      kind: parseNameKind(hit.kind) || kindForGlossaryKey(glossary, source),
      inGlossary: known.has(source),
      seenIn: id === undefined ? [] : [id],
    });
  }
  return [...bySource.values()].sort((a, b) => a.source.localeCompare(b.source, 'zh'));
}
