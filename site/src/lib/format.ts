/** Placeholder used throughout the site for missing / unusable values. */
export const EMPTY = "—";

/**
 * Thousands-separated integer rendering.
 *
 * Defensive: token counts and question totals come from JSON payloads that may
 * omit fields, so `null`/`undefined`/`NaN`/`Infinity`/non-numeric values render
 * as the em-dash placeholder instead of throwing a `TypeError` (or printing
 * "NaN") during table rendering.
 */
export function fmtInt(value: unknown): string {
  if (value == null || value === "") return EMPTY;
  const n = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(n)) return EMPTY;
  return n.toLocaleString("en-US");
}

/** Compact axis formatting (1_200 -> "1K"). Non-finite values become the placeholder. */
export function kFmt(value: unknown): string {
  if (value == null || value === "") return EMPTY;
  const v = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(v)) return EMPTY;
  return v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `${Math.round(v / 1e3)}K` : `${v}`;
}

/** Fixed-decimal rendering that never throws on missing / non-numeric data. */
export function fixed(value: unknown, digits: number): string {
  if (value == null || value === "") return EMPTY;
  const v = typeof value === "number" ? value : Number(value);
  return Number.isFinite(v) ? v.toFixed(digits) : EMPTY;
}
