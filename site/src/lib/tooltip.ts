/**
 * ECharts tooltip markup builders.
 *
 * Kept free of echarts/DOM imports so the escaping behaviour can be exercised
 * by the Python regression suite (via `node`). Every value interpolated into
 * the returned HTML goes through `escapeHtml` / a numeric formatter first —
 * model names and benchmark labels are untrusted input.
 */
import { escapeHtml } from "./escape";
import { fixed, kFmt } from "./format";

/** Scatter tooltip: estimated cost per run vs. overall score. */
export function costTooltip(textColor: unknown, data: readonly unknown[]): string {
  const [cost, score, tps, name] = data;
  return [
    `<b style="color:${escapeHtml(textColor)}">${escapeHtml(name)}</b>`,
    `score ${fixed(score, 1)} · $${fixed(cost, 4)}/run`,
    `${fixed(tps, 0)} tok/s out`,
  ].join("<br/>");
}

/** Scatter tooltip: thinking tokens per run vs. overall score. */
export function thinkingTooltip(textColor: unknown, data: readonly unknown[]): string {
  const [think, score, name] = data;
  return [
    `<b style="color:${escapeHtml(textColor)}">${escapeHtml(name)}</b>`,
    `score ${fixed(score, 1)} · ${escapeHtml(kFmt(think))} thinking tok`,
  ].join("<br/>");
}

/** Heatmap cell tooltip: model × benchmark. */
export function heatmapTooltip(
  textColor: unknown,
  model: unknown,
  benchmark: unknown,
  data: readonly unknown[],
): string {
  const [, , v, correct, total, wilson] = data;
  const header =
    `<b style="color:${escapeHtml(textColor)}">${escapeHtml(model)}</b>` +
    ` · ${escapeHtml(benchmark)}`;
  return v == null
    ? `${header}<br/>not attempted`
    : `${header}<br/>${escapeHtml(v)}% (${escapeHtml(correct)}/${escapeHtml(total)}) ±${escapeHtml(wilson)}pp`;
}
