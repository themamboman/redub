/**
 * CSV writing and reading for the human review steps.
 *
 * Hand-rolled rather than a dependency because the requirements are narrow but
 * specific: the files are opened in Excel, and they contain Cantonese text with
 * commas, quotes and newlines in it, any of which corrupts a naive split(',').
 */

import { RedubError } from './log.js';

/** Quote a field only when it needs it, so the file stays readable in a diff. */
export function csvField(value: string | number | boolean): string {
  const s = String(value);
  if (!/[",\r\n]/.test(s)) return s;
  return `"${s.replace(/"/g, '""')}"`;
}

export function csvRow(values: Array<string | number | boolean>): string {
  return values.map(csvField).join(',');
}

/**
 * Serialise rows with a header.
 *
 * A UTF-8 BOM is prepended deliberately: without it Excel on Windows reads the
 * file as the local code page and turns every Chinese character into mojibake,
 * which makes the speaker mapping step impossible to do.
 */
export function toCsv(
  header: readonly string[],
  rows: ReadonlyArray<ReadonlyArray<string | number | boolean>>,
): string {
  const lines = [csvRow([...header]), ...rows.map((r) => csvRow([...r]))];
  return `\ufeff${lines.join('\r\n')}\r\n`;
}

/**
 * Parse a CSV file into records keyed by the header names.
 *
 * Handles quoted fields, escaped quotes, embedded newlines, both line endings,
 * and a leading BOM, since the file comes back from a spreadsheet that may have
 * rewritten all of those.
 */
export function parseCsv(text: string): Array<Record<string, string>> {
  // Excel may write a UTF-8 BOM; a double-save can leave more than one.
  // Also drop the latin-1 misread of EF BB BF (`ï»¿`) on the first cell.
  const src = text.replace(/^(?:\ufeff|\u00EF\u00BB\u00BF)+/, '');
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let quoted = false;
  let i = 0;

  const endField = (): void => {
    row.push(field);
    field = '';
  };
  const endRow = (): void => {
    endField();
    // Skip blank lines, including the trailing newline every editor adds.
    if (row.length > 1 || row[0] !== '') rows.push(row);
    row = [];
  };

  while (i < src.length) {
    const c = src[i] as string;

    if (quoted) {
      if (c === '"') {
        if (src[i + 1] === '"') {
          field += '"';
          i += 2;
          continue;
        }
        quoted = false;
        i++;
        continue;
      }
      field += c;
      i++;
      continue;
    }

    if (c === '"' && field === '') {
      quoted = true;
      i++;
      continue;
    }
    if (c === ',') {
      endField();
      i++;
      continue;
    }
    if (c === '\r') {
      if (src[i + 1] === '\n') i++;
      endRow();
      i++;
      continue;
    }
    if (c === '\n') {
      endRow();
      i++;
      continue;
    }
    field += c;
    i++;
  }
  if (field !== '' || row.length > 0) endRow();

  const header = rows.shift();
  if (!header) throw new RedubError('The CSV file is empty.');

  const names = header.map((h) => h.replace(/^(?:\ufeff|\u00EF\u00BB\u00BF)+/, '').trim());
  return rows.map((r, rowIndex) => {
    if (r.length !== names.length) {
      throw new RedubError(
        `CSV row ${rowIndex + 2} has ${r.length} fields but the header has ${names.length}.`,
        'Re-export as CSV (not CSV UTF-8 with semicolons) and keep the header row intact.',
      );
    }
    const rec: Record<string, string> = {};
    names.forEach((n, ci) => {
      rec[n] = (r[ci] ?? '').trim();
    });
    return rec;
  });
}

/** Confirm the expected columns are present, listing what is actually there. */
export function requireColumns(
  rows: Array<Record<string, string>>,
  required: readonly string[],
  file: string,
): void {
  const present = new Set(Object.keys(rows[0] ?? {}));
  const missing = required.filter((c) => !present.has(c));
  if (missing.length > 0) {
    throw new RedubError(
      `${file} is missing column(s): ${missing.join(', ')}`,
      `Found: ${[...present].join(', ') || '(no columns)'}`,
    );
  }
}
