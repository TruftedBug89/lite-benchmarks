export type RankValue = number | null | undefined;

export const MEDALS = ["🥇", "🥈", "🥉"] as const;

/**
 * Competition ranks (1 = best) derived from the metric values themselves.
 *
 * Ranks must never be derived from display order: sorting the leaderboard
 * ascending would otherwise hand the gold medal to the lowest-scoring model.
 * Missing / non-finite values are unranked and come back as `null`.
 * Ties share the better rank (1, 1, 3).
 */
export function computeRanks(values: readonly RankValue[]): (number | null)[] {
  const ranks: (number | null)[] = new Array(values.length).fill(null);
  const scored: { index: number; value: number }[] = [];
  values.forEach((raw, index) => {
    const value = typeof raw === "number" ? raw : Number(raw);
    if (raw != null && raw !== "" && Number.isFinite(value)) scored.push({ index, value });
  });

  scored.sort((a, b) => b.value - a.value);

  let previous: number | null = null;
  let previousRank = 0;
  scored.forEach((entry, position) => {
    const rank = previous !== null && entry.value === previous ? previousRank : position + 1;
    ranks[entry.index] = rank;
    previous = entry.value;
    previousRank = rank;
  });
  return ranks;
}

/** Badge shown in the table's "#" column for a competition rank. */
export function rankBadge(rank: number | null): string {
  if (rank == null) return "—";
  if (rank === 1) return MEDALS[0];
  if (rank === 2) return MEDALS[1];
  if (rank === 3) return MEDALS[2];
  return String(rank);
}
