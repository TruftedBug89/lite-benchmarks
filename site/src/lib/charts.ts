import { BarChart, HeatmapChart, RadarChart, ScatterChart, LineChart } from "echarts/charts";
import {
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  RadarComponent,
  TooltipComponent,
  VisualMapComponent,
} from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { MODEL_COLORS, modelColor, summary } from "./data";

const escapeHtml = (unsafe: string): string =>
  unsafe.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#039;");

echarts.use([
  BarChart,
  HeatmapChart,
  RadarChart,
  ScatterChart,
  LineChart,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  RadarComponent,
  TooltipComponent,
  VisualMapComponent,
  CanvasRenderer,
]);

type Opt = echarts.EChartsOption;

const MONO = '"JetBrains Mono", ui-monospace, monospace';

interface Theme {
  fg: string;
  muted: string;
  grid: string;
  axis: string;
  panel: string;
  edge: string;
  base: string;
}

const theme = (dark: boolean): Theme =>
  dark
    ? {
        fg: "#e7ebf5",
        muted: "#8d96ad",
        grid: "rgba(146,162,200,0.08)",
        axis: "#2a3350",
        panel: "#1a2234",
        edge: "#2a3350",
        base: "#0e131f",
      }
    : {
        fg: "#171f31",
        muted: "#5c6577",
        grid: "rgba(18,25,45,0.07)",
        axis: "#d8dbe2",
        panel: "#ffffff",
        edge: "#e2e4ea",
        base: "#f6f6f2",
      };

const tooltip = (t: Theme) => ({
  backgroundColor: t.panel,
  borderColor: t.edge,
  borderWidth: 1,
  padding: [8, 12] as [number, number],
  textStyle: { color: t.fg, fontSize: 12, fontFamily: MONO },
  extraCssText: "border-radius:8px;box-shadow:0 10px 30px rgba(0,0,0,.28);z-index:9999;",
});

const legend = (t: Theme) => ({
  bottom: 0,
  icon: "circle",
  itemWidth: 8,
  itemHeight: 8,
  itemGap: 16,
  textStyle: { color: t.muted, fontSize: 11, fontFamily: MONO },
});

const axisLabel = (t: Theme) => ({ color: t.muted, fontFamily: MONO, fontSize: 11 });

const scored = summary.models.filter((m) => m.overall != null);

const kFmt = (v: number): string => {
  if (!Number.isFinite(v)) return "—";
  return v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `${Math.round(v / 1e3)}K` : `${v}`;
};

function costOption(t: Theme): Opt {
  const pts = scored.filter((m) => m.cost_usd != null);
  if (pts.length === 0) {
    return { title: { text: "No cost data yet", left: "center", top: "center", textStyle: { color: t.muted, fontFamily: MONO, fontSize: 12 } } };
  }
  const maxTps = Math.max(...pts.map((m) => m.avg_tps ?? 0), 1);
  return {
    grid: { left: 52, right: 28, top: 24, bottom: 58 },
    tooltip: {
      ...tooltip(t),
      trigger: "item",
      formatter: (p: any) => {
        const [cost, score, tps, name] = p.data;
        return `<b style="color:${t.fg}">${escapeHtml(name)}</b><br/>score ${score.toFixed(1)}% · $${cost.toFixed(4)}/run<br/>${tps} tok/s out`;
      },
    },
    xAxis: {
      type: "value",
      scale: true,
      name: "est. cost per full run (USD)",
      nameLocation: "middle",
      nameGap: 34,
      nameTextStyle: { color: t.muted, fontFamily: MONO, fontSize: 11 },
      axisLabel: { ...axisLabel(t), formatter: "${value}" },
      splitLine: { lineStyle: { color: t.grid } },
      axisLine: { lineStyle: { color: t.axis } },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 100,
      axisLabel: { ...axisLabel(t), formatter: "{value}%" },
      splitLine: { lineStyle: { color: t.grid } },
      axisLine: { show: false },
    },
    series: [
      {
        type: "scatter",
        symbolSize: (d: number[]) => 12 + ((d[2] as number) / maxTps) * 26,
        data: pts.map((m) => ({
          value: [m.cost_usd, (m.overall ?? 0) * 100, m.avg_tps ?? 0, m.name],
          itemStyle: { color: modelColor(summary.models.indexOf(m)), opacity: 0.88 },
        })),
        emphasis: { scale: 1.25 },
      },
    ],
  };
}

/** Artificial Analysis style Quality vs Output Speed (TPS) scatter chart */
function speedOption(t: Theme): Opt {
  const pts = summary.models.filter((m) => m.avg_tps != null && m.overall != null);
  if (pts.length === 0) {
    return { title: { text: "No speed benchmark data yet", left: "center", top: "center", textStyle: { color: t.muted, fontFamily: MONO, fontSize: 12 } } };
  }
  const avgTps = pts.reduce((a, b) => a + (b.avg_tps || 0), 0) / pts.length;
  const avgScore = (pts.reduce((a, b) => a + (b.overall || 0), 0) / pts.length) * 100;

  return {
    grid: { left: 52, right: 40, top: 28, bottom: 64 },
    tooltip: {
      ...tooltip(t),
      trigger: "item",
      formatter: (p: any) => {
        const [tps, score, timeMs, name, prov] = p.data;
        return `<b style="color:${t.fg}">${escapeHtml(name)}</b> <span style="color:${t.muted}">(${escapeHtml(prov)})</span><br/>Quality Score: <b>${score.toFixed(1)}%</b><br/>Speed: <b>${tps} tokens/sec</b><br/>Avg Latency: <b>${(timeMs / 1000).toFixed(1)}s</b>`;
      },
    },
    xAxis: {
      type: "value",
      scale: true,
      name: "Output Speed (Tokens / Second) → Faster",
      nameLocation: "middle",
      nameGap: 36,
      nameTextStyle: { color: t.muted, fontFamily: MONO, fontSize: 11 },
      axisLabel: { ...axisLabel(t), formatter: "{value} tps" },
      splitLine: { lineStyle: { color: t.grid } },
      axisLine: { lineStyle: { color: t.axis } },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 100,
      name: "Overall Quality (%)",
      nameTextStyle: { color: t.muted, fontFamily: MONO, fontSize: 11 },
      axisLabel: { ...axisLabel(t), formatter: "{value}%" },
      splitLine: { lineStyle: { color: t.grid } },
      axisLine: { show: false },
    },
    series: [
      {
        type: "scatter",
        symbolSize: 18,
        data: pts.map((m) => ({
          value: [m.avg_tps, (m.overall ?? 0) * 100, m.avg_time_ms ?? 0, m.name, m.provider],
          itemStyle: {
            color: modelColor(summary.models.indexOf(m)),
            borderColor: t.panel,
            borderWidth: 2,
            shadowBlur: 8,
            shadowColor: "rgba(0,0,0,0.3)",
          },
          label: {
            show: true,
            position: "top",
            formatter: () => m.name.split(" ")[0],
            color: t.muted,
            fontSize: 10,
            fontFamily: MONO,
          },
        })),
        markLine: {
          silent: true,
          symbol: "none",
          lineStyle: { type: "dashed", color: t.edge, width: 1 },
          data: [
            { xAxis: avgTps, label: { formatter: `Avg Speed: ${avgTps.toFixed(0)} tps`, color: t.muted, fontSize: 10, fontFamily: MONO } },
            { yAxis: avgScore, label: { formatter: `Avg Score: ${avgScore.toFixed(0)}%`, color: t.muted, fontSize: 10, fontFamily: MONO } },
          ],
        },
        emphasis: { scale: 1.3 },
      },
    ],
  };
}

function radarOption(t: Theme): Opt {
  const top = scored.slice(0, 5);
  if (top.length === 0) {
    return { title: { text: "No scored models yet", left: "center", top: "center", textStyle: { color: t.muted, fontFamily: MONO, fontSize: 12 } } };
  }
  const cats = summary.categories.filter((c) => top.some((m) => m.categories[c.key] != null));
  if (cats.length === 0) {
    return { title: { text: "No category data", left: "center", top: "center", textStyle: { color: t.muted, fontFamily: MONO, fontSize: 12 } } };
  }
  return {
    tooltip: { ...tooltip(t), trigger: "item" },
    legend: { ...legend(t), data: top.map((m) => m.name) },
    radar: {
      indicator: cats.map((c) => ({ name: `${c.icon} ${c.label}`, max: 100 })),
      center: ["50%", "46%"],
      radius: "64%",
      axisName: { color: t.muted, fontFamily: MONO, fontSize: 11 },
      splitLine: { lineStyle: { color: t.grid } },
      splitArea: { show: false },
      axisLine: { lineStyle: { color: t.grid } },
    },
    series: [
      {
        type: "radar",
        data: top.map((m) => ({
          name: m.name,
          value: cats.map((c) => Math.round((m.categories[c.key] ?? 0) * 1000) / 10),
          lineStyle: { width: 2, color: modelColor(summary.models.indexOf(m)) },
          itemStyle: { color: modelColor(summary.models.indexOf(m)) },
          areaStyle: { color: modelColor(summary.models.indexOf(m)), opacity: 0.07 },
          symbol: "circle",
          symbolSize: 4,
        })),
      },
    ],
  };
}

function catbarsOption(t: Theme): Opt {
  const top = scored.slice(0, 5);
  if (top.length === 0) {
    return { title: { text: "No scored models yet", left: "center", top: "center", textStyle: { color: t.muted, fontFamily: MONO, fontSize: 12 } } };
  }
  const cats = summary.categories;
  return {
    grid: { left: 40, right: 12, top: 16, bottom: 64 },
    tooltip: {
      ...tooltip(t),
      trigger: "axis",
      axisPointer: { type: "shadow", shadowStyle: { color: t.grid } },
      valueFormatter: (v: any) => (v == null ? "—" : `${Number(v).toFixed(1)}%`),
    },
    legend: { ...legend(t), data: top.map((m) => m.name) },
    xAxis: {
      type: "category",
      data: cats.map((c) => `${c.icon} ${c.label}`),
      axisLabel: { ...axisLabel(t), interval: 0 },
      axisLine: { lineStyle: { color: t.axis } },
      axisTick: { show: false },
    },
    yAxis: {
      type: "value",
      max: 100,
      axisLabel: { ...axisLabel(t), formatter: "{value}%" },
      splitLine: { lineStyle: { color: t.grid } },
      axisLine: { show: false },
    },
    series: top.map((m) => ({
      name: m.name,
      type: "bar" as const,
      barGap: "12%",
      barMaxWidth: 13,
      itemStyle: {
        color: modelColor(summary.models.indexOf(m)),
        borderRadius: [3, 3, 0, 0],
      },
      data: cats.map((c) =>
        m.categories[c.key] == null ? null : Math.round((m.categories[c.key] as number) * 1000) / 10,
      ),
    })),
  };
}

function heatmapOption(t: Theme): Opt {
  const models = summary.models;
  const benches = summary.benchmarks;
  const data: [number, number, number | null, number, number, number][] = [];
  models.forEach((m, y) =>
    benches.forEach((b, x) => {
      const e = m.benchmarks[b.key];
      data.push([x, y, e && e.score != null ? Math.round(e.score * 100) : null, e?.correct ?? 0, e?.total ?? 0, e?.wilson ?? 0]);
    }),
  );
  return {
    grid: { left: 138, right: 16, top: 8, bottom: 96 },
    tooltip: {
      ...tooltip(t),
      formatter: (p: any) => {
        const [x, y, v, correct, total, wilson] = p.data;
        const name = `<b style="color:${t.fg}">${escapeHtml(models[y].name)}</b> · ${escapeHtml(benches[x].display)}`;
        return v == null
          ? `${name}<br/>not attempted`
          : `${name}<br/>${v}% (${correct}/${total}) ±${wilson}pp`;
      },
    },
    xAxis: {
      type: "category",
      data: benches.map((b) => b.display),
      position: "bottom",
      axisLabel: { ...axisLabel(t), fontSize: 10, interval: 0, rotate: 32 },
      axisLine: { lineStyle: { color: t.axis } },
      axisTick: { show: false },
      splitArea: { show: false },
    },
    yAxis: {
      type: "category",
      data: models.map((m) => m.name),
      axisLabel: { ...axisLabel(t), color: t.fg },
      axisLine: { show: false },
      axisTick: { show: false },
      splitArea: { show: false },
    },
    visualMap: {
      min: 0,
      max: 100,
      orient: "horizontal",
      left: "center",
      bottom: 56,
      itemWidth: 10,
      itemHeight: 90,
      text: ["100", "0"],
      textStyle: { color: t.muted, fontFamily: MONO, fontSize: 10 },
      inRange: { color: ["#f87171", "#f0b429", "#34d399"] },
    },
    series: [
      {
        type: "heatmap",
        data,
        itemStyle: { borderColor: t.base, borderWidth: 3, borderRadius: 4 },
        label: {
          show: models.length <= 8,
          formatter: (p: any) => {
            // `p.data` is the [x, y, score, correct, total, wilson] tuple we
            // build above, but defend against a short/absent tuple so a
            // malformed cell cannot throw during render. The value is already
            // numeric (or null) — never interpolated as raw HTML here.
            const v: number | null = p?.data?.[2] ?? null;
            if (v == null) return "{dash|–}";
            return v <= 50 ? `{lo|${v}}` : `${v}`;
          },
          color: "#101418",
          fontWeight: 600,
          fontSize: 10,
          fontFamily: MONO,
          rich: {
            lo: { color: "#f2f4f8", fontWeight: 600, fontSize: 10, fontFamily: MONO },
            dash: { color: t.muted, fontWeight: 400, fontSize: 10, fontFamily: MONO },
          },
        },
        emphasis: { itemStyle: { shadowBlur: 12, shadowColor: "rgba(0,0,0,0.4)" } },
      },
    ],
  };
}

function tokensOption(t: Theme): Opt {
  const models = summary.models.filter((m) => m.tokens.total > 0);
  if (models.length === 0) {
    return { title: { text: "No token data yet", left: "center", top: "center", textStyle: { color: t.muted, fontFamily: MONO, fontSize: 12 } } };
  }
  const seg = (key: "input" | "thinking" | "output", name: string, color: string, last = false) => ({
    name,
    type: "bar" as const,
    stack: "tokens",
    barMaxWidth: 30,
    itemStyle: { color, borderRadius: last ? [3, 3, 0, 0] : 0 },
    data: models.map((m) => m.tokens[key]),
  });
  return {
    grid: { left: 52, right: 12, top: 16, bottom: 64 },
    tooltip: {
      ...tooltip(t),
      trigger: "axis",
      axisPointer: { type: "shadow", shadowStyle: { color: t.grid } },
      valueFormatter: (v: any) => kFmt(Number(v)),
    },
    legend: { ...legend(t), data: ["Input", "Thinking", "Output"] },
    xAxis: {
      type: "category",
      data: models.map((m) => m.name),
      axisLabel: { ...axisLabel(t), interval: 0, rotate: models.length > 3 ? 14 : 0 },
      axisLine: { lineStyle: { color: t.axis } },
      axisTick: { show: false },
    },
    yAxis: {
      type: "value",
      axisLabel: { ...axisLabel(t), formatter: (v: number) => kFmt(v) },
      splitLine: { lineStyle: { color: t.grid } },
      axisLine: { show: false },
    },
    series: [
      seg("input", "Input", "#60a5fa"),
      seg("thinking", "Thinking", "#a78bfa"),
      seg("output", "Output", "#2dd4bf", true),
    ],
  };
}

function thinkingOption(t: Theme): Opt {
  const pts = scored;
  if (pts.length === 0) {
    return { title: { text: "No scored models yet", left: "center", top: "center", textStyle: { color: t.muted, fontFamily: MONO, fontSize: 12 } } };
  }
  return {
    grid: { left: 48, right: 120, top: 20, bottom: 56 },
    tooltip: {
      ...tooltip(t),
      trigger: "item",
      formatter: (p: any) => {
        const [think, score, name] = p.data;
        return `<b style="color:${t.fg}">${escapeHtml(name)}</b><br/>score ${score.toFixed(1)} · ${kFmt(think)} thinking tok`;
      },
    },
    xAxis: {
      type: "value",
      name: "thinking tokens per run",
      nameLocation: "middle",
      nameGap: 34,
      nameTextStyle: { color: t.muted, fontFamily: MONO, fontSize: 11 },
      axisLabel: { ...axisLabel(t), formatter: (v: number) => kFmt(v) },
      splitLine: { lineStyle: { color: t.grid } },
      axisLine: { lineStyle: { color: t.axis } },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 100,
      axisLabel: axisLabel(t),
      splitLine: { lineStyle: { color: t.grid } },
      axisLine: { show: false },
    },
    series: [
      {
        type: "scatter",
        symbolSize: 13,
        data: pts.map((m) => ({
          value: [m.tokens.thinking, (m.overall ?? 0) * 100, m.name],
          itemStyle: { color: modelColor(summary.models.indexOf(m)), opacity: 0.9 },
          label: {
            show: true,
            position: "right",
            formatter: () => m.name,
            color: t.muted,
            fontSize: 10,
            fontFamily: MONO,
          },
        })),
        emphasis: { scale: 1.3 },
      },
    ],
  };
}

/** Builder for category-specific leaderboards (e.g. Best Coding AI, Best Math AI) */
export function buildCategoryLeaderOption(catKey: string, t: Theme): Opt {
  const cat = summary.categories.find((c) => c.key === catKey);
  const catName = cat ? cat.label : catKey;
  const benches = summary.benchmarks.filter((b) => b.category === catKey || (cat && cat.benchmarks.includes(b.key)));

  const activeModels = summary.models
    .filter((m) => {
      if (m.categories[catKey] != null) return true;
      return benches.some((b) => m.benchmarks[b.key]?.score != null);
    })
    .map((m) => {
      const score = m.categories[catKey] ?? 0;
      return { model: m, score: score * 100 };
    })
    .sort((a, b) => b.score - a.score);

  if (activeModels.length === 0) {
    return {
      title: {
        text: `No models evaluated on ${catName} benchmarks yet`,
        left: "center",
        top: "center",
        textStyle: { color: t.muted, fontFamily: MONO, fontSize: 12 },
      },
    };
  }

  const modelNames = activeModels.map((x) => x.model.name).reverse();

  return {
    grid: { left: 160, right: 60, top: 20, bottom: 30 },
    tooltip: {
      ...tooltip(t),
      trigger: "axis",
      axisPointer: { type: "shadow", shadowStyle: { color: t.grid } },
      formatter: (params: any) => {
        const item = params[0];
        const m = activeModels.find((x) => x.model.name === item.name)?.model;
        if (!m) return "";
        let html = `<b style="color:${t.fg}">${escapeHtml(m.name)}</b> <span style="color:${t.muted}">(${escapeHtml(m.provider)})</span><br/>`;
        html += `${catName} Aggregate: <b>${item.value.toFixed(1)}%</b><br/><hr style="border-color:${t.edge};margin:4px 0"/>`;
        benches.forEach((b) => {
          const res = m.benchmarks[b.key];
          if (res && res.score != null) {
            html += `<span style="color:${t.muted}">${escapeHtml(b.display)}:</span> <b>${(res.score * 100).toFixed(1)}%</b> (${res.correct}/${res.total})<br/>`;
          }
        });
        return html;
      },
    },
    xAxis: {
      type: "value",
      min: 0,
      max: 100,
      axisLabel: { ...axisLabel(t), formatter: "{value}%" },
      splitLine: { lineStyle: { color: t.grid } },
      axisLine: { lineStyle: { color: t.axis } },
    },
    yAxis: {
      type: "category",
      data: modelNames,
      axisLabel: { ...axisLabel(t), color: t.fg, fontSize: 11, width: 140, overflow: "truncate" },
      axisLine: { lineStyle: { color: t.axis } },
      axisTick: { show: false },
    },
    series: [
      {
        name: catName,
        type: "bar",
        barMaxWidth: 20,
        data: activeModels.map((x) => ({
          value: Math.round(x.score * 10) / 10,
          itemStyle: {
            color: modelColor(summary.models.indexOf(x.model)),
            borderRadius: [0, 4, 4, 0],
          },
        })).reverse(),
        label: {
          show: true,
          position: "right",
          formatter: "{c}%",
          color: t.fg,
          fontFamily: MONO,
          fontSize: 11,
          fontWeight: 600,
        },
      },
    ],
  };
}

/** Builder for individual benchmark result bar charts */
export function buildBenchmarkResultOption(benchKey: string, t: Theme): Opt {
  const bench = summary.benchmarks.find((b) => b.key === benchKey) || {
    key: benchKey,
    display: benchKey,
    category: "",
    sampled: 50,
    full_dataset: "",
    verification: "",
    source: "",
    paper: "",
    description: "",
  };

  const active = summary.models
    .filter((m) => m.benchmarks[benchKey] && m.benchmarks[benchKey].score != null)
    .map((m) => ({
      model: m,
      res: m.benchmarks[benchKey],
      score: (m.benchmarks[benchKey].score as number) * 100,
    }))
    .sort((a, b) => b.score - a.score);

  if (active.length === 0) {
    return {
      title: {
        text: `No model runs recorded for ${bench.display} yet`,
        left: "center",
        top: "center",
        textStyle: { color: t.muted, fontFamily: MONO, fontSize: 12 },
      },
    };
  }

  const modelNames = active.map((x) => x.model.name).reverse();

  return {
    grid: { left: 160, right: 90, top: 20, bottom: 30 },
    tooltip: {
      ...tooltip(t),
      trigger: "item",
      formatter: (p: any) => {
        const item = active.find((x) => x.model.name === p.name);
        if (!item) return "";
        return `<b style="color:${t.fg}">${escapeHtml(item.model.name)}</b> <span style="color:${t.muted}">(${escapeHtml(item.model.provider)})</span><br/>Score: <b>${item.score.toFixed(1)}%</b> (${item.res.correct}/${item.res.total})<br/>95% Wilson CI: <b>±${item.res.wilson}pp</b>`;
      },
    },
    xAxis: {
      type: "value",
      min: 0,
      max: 100,
      axisLabel: { ...axisLabel(t), formatter: "{value}%" },
      splitLine: { lineStyle: { color: t.grid } },
      axisLine: { lineStyle: { color: t.axis } },
    },
    yAxis: {
      type: "category",
      data: modelNames,
      axisLabel: { ...axisLabel(t), color: t.fg, fontSize: 11, width: 140, overflow: "truncate" },
      axisLine: { lineStyle: { color: t.axis } },
      axisTick: { show: false },
    },
    series: [
      {
        name: bench.display,
        type: "bar",
        barMaxWidth: 18,
        data: active.map((x) => ({
          name: x.model.name,
          value: Math.round(x.score * 10) / 10,
          itemStyle: {
            color: modelColor(summary.models.indexOf(x.model)),
            borderRadius: [0, 4, 4, 0],
          },
        })).reverse(),
        label: {
          show: true,
          position: "right",
          formatter: (p: any) => {
            const item = active.find((x) => x.model.name === p.name);
            return item ? `${p.value}% (${item.res.correct}/${item.res.total})` : `${p.value}%`;
          },
          color: t.fg,
          fontFamily: MONO,
          fontSize: 10,
        },
      },
    ],
  };
}

const builders: Record<string, (t: Theme) => Opt> = {
  cost: costOption,
  speed: speedOption,
  quality_speed: speedOption,
  radar: radarOption,
  catbars: catbarsOption,
  heatmap: heatmapOption,
  tokens: tokensOption,
  thinking: thinkingOption,
  coding_arena: (t) => buildCategoryLeaderOption("coding", t),
  science_arena: (t) => buildCategoryLeaderOption("science", t),
  math_arena: (t) => buildCategoryLeaderOption("math", t),
  instruction_arena: (t) => buildCategoryLeaderOption("instruction", t),
  knowledge_arena: (t) => buildCategoryLeaderOption("knowledge", t),
};

const instances = new Map<HTMLElement, echarts.ECharts>();
const built = new Set<HTMLElement>();
let current: Theme = theme(true);

export function build(el: HTMLElement) {
  const chartType = el.dataset.chart ?? "";
  let opt: Opt | undefined;

  if (chartType.startsWith("bench:")) {
    const benchKey = chartType.slice(6);
    opt = buildBenchmarkResultOption(benchKey, current);
  } else if (chartType.startsWith("cat:")) {
    const catKey = chartType.slice(4);
    opt = buildCategoryLeaderOption(catKey, current);
  } else {
    const builder = builders[chartType];
    if (builder) opt = builder(current);
  }

  if (!opt) return;

  let chart = instances.get(el);
  if (!chart) {
    chart = echarts.init(el);
    instances.set(el, chart);
  }
  chart.setOption(opt, true);
  built.add(el);
}

export function updateChart(el: HTMLElement, newChartType: string) {
  el.setAttribute("data-chart", newChartType);
  build(el);
}

export function initCharts() {
  current = theme(document.documentElement.classList.contains("dark"));
  const els = Array.from(document.querySelectorAll<HTMLElement>("[data-chart]"));

  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (e.isIntersecting) {
          build(e.target as HTMLElement);
          io.unobserve(e.target);
        }
      }
    },
    { rootMargin: "140px" },
  );
  els.forEach((el) => io.observe(el));

  const ro = new ResizeObserver((entries) => {
    for (const e of entries) instances.get(e.target as HTMLElement)?.resize();
  });
  els.forEach((el) => ro.observe(el));

  window.addEventListener("lb-theme", (ev) => {
    current = theme((ev as CustomEvent<boolean>).detail);
    built.forEach((el) => build(el));
  });
}

export { MODEL_COLORS };
