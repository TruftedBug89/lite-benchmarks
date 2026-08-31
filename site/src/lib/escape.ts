/**
 * Escaping helper for every place where a value is interpolated into markup.
 *
 * Model names, benchmark labels and category titles originate from
 * user-editable files (`config.yaml`, `custom_models.json`) and from result
 * payloads, so they are untrusted input and must never be interpolated raw.
 */
export function escapeHtml(value: unknown): string {
  if (value == null) return "";
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}
