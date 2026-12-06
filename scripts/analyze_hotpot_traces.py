from pathlib import Path

import numpy as np
import pandas as pd


TRACE_PATH = Path("data/traces/hotpotqa_100.csv")


def pct(x):
    return 100.0 * x


def main():
    df = pd.read_csv(TRACE_PATH)

    print("=" * 80)
    print("ROBUSTCOMPUTE — HOTPOTQA 100-TASK ANALYSIS")
    print("=" * 80)
    print(f"Tasks: {len(df)}")

    # ------------------------------------------------------------------
    # 1. QUALITY
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("1. ACTION QUALITY")
    print("=" * 80)

    for action in ["base", "reason", "retrieve"]:
        print(
            f"{action.upper():<10} "
            f"EM={df[f'{action}_em'].mean():.4f}  "
            f"F1={df[f'{action}_f1'].mean():.4f}"
        )

    # ------------------------------------------------------------------
    # 2. MARGINAL UTILITY RELATIVE TO BASE
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("2. MARGINAL UTILITY RELATIVE TO BASE")
    print("=" * 80)

    for action in ["reason", "retrieve"]:
        d_em = df[f"delta_{action}_em"]
        d_f1 = df[f"delta_{action}_f1"]

        print(f"\n{action.upper()}")
        print(f"  EM improves:  {(d_em > 0).sum():3d} ({pct((d_em > 0).mean()):5.1f}%)")
        print(f"  EM unchanged: {(d_em == 0).sum():3d} ({pct((d_em == 0).mean()):5.1f}%)")
        print(f"  EM worsens:   {(d_em < 0).sum():3d} ({pct((d_em < 0).mean()):5.1f}%)")
        print(f"  Mean ΔEM:     {d_em.mean():.4f}")

        print(f"  F1 improves:  {(d_f1 > 0).sum():3d} ({pct((d_f1 > 0).mean()):5.1f}%)")
        print(f"  F1 unchanged: {(d_f1 == 0).sum():3d} ({pct((d_f1 == 0).mean()):5.1f}%)")
        print(f"  F1 worsens:   {(d_f1 < 0).sum():3d} ({pct((d_f1 < 0).mean()):5.1f}%)")
        print(f"  Mean ΔF1:     {d_f1.mean():.4f}")

    # ------------------------------------------------------------------
    # 3. COMPLEMENTARITY
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("3. POSITIVE MARGINAL-UTILITY COMPLEMENTARITY")
    print("=" * 80)

    r_pos = df["delta_reason_f1"] > 0
    t_pos = df["delta_retrieve_f1"] > 0

    reason_only = r_pos & ~t_pos
    retrieve_only = t_pos & ~r_pos
    both = r_pos & t_pos
    neither = ~r_pos & ~t_pos

    print(f"REASON only improves:   {reason_only.sum():3d} ({pct(reason_only.mean()):5.1f}%)")
    print(f"RETRIEVE only improves: {retrieve_only.sum():3d} ({pct(retrieve_only.mean()):5.1f}%)")
    print(f"Both improve:           {both.sum():3d} ({pct(both.mean()):5.1f}%)")
    print(f"Neither improves:       {neither.sum():3d} ({pct(neither.mean()):5.1f}%)")

    # Cases where REASON beats RETRIEVE even if it doesn't beat BASE
    reason_beats_retrieve = df["reason_f1"] > df["retrieve_f1"]
    retrieve_beats_reason = df["retrieve_f1"] > df["reason_f1"]
    tied = df["retrieve_f1"] == df["reason_f1"]

    print("\nPairwise REASON vs RETRIEVE:")
    print(f"  REASON better:   {reason_beats_retrieve.sum():3d}")
    print(f"  RETRIEVE better: {retrieve_beats_reason.sum():3d}")
    print(f"  Equal:           {tied.sum():3d}")

    # ------------------------------------------------------------------
    # 4. INCREMENTAL RESOURCE COSTS
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("4. INCREMENTAL ACTION RESOURCE COST")
    print("=" * 80)

    print("\nREASON:")
    print(f"  Mean output tokens: {df['reason_output_tokens'].mean():.2f}")
    print(f"  Mean latency:       {df['reason_latency_ms'].mean():.2f} ms")
    print(f"  Mean GPU energy:    {df['reason_energy_j'].mean():.2f} J")

    print("\nRETRIEVE:")
    print(f"  Mean output tokens:       {df['retrieve_output_tokens'].mean():.2f}")
    print(f"  Mean retrieval latency:   {df['retrieval_latency_ms'].mean():.2f} ms")
    print(f"  Mean generation latency:  {df['retrieve_generation_latency_ms'].mean():.2f} ms")
    print(f"  Mean total action latency:{df['retrieve_total_action_latency_ms'].mean():.2f} ms")
    print(f"  Mean generation energy:   {df['retrieve_energy_j'].mean():.2f} J")

    # ------------------------------------------------------------------
    # 5. END-TO-END PATH COSTS
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("5. END-TO-END PATH COST")
    print("=" * 80)

    # STOP = BASE only
    stop_latency = df["base_latency_ms"]
    stop_energy = df["base_energy_j"]
    stop_tokens = df["base_total_tokens"]

    # Current v1 actions are independent escalations after BASE.
    reason_latency = df["base_latency_ms"] + df["reason_latency_ms"]
    reason_energy = df["base_energy_j"] + df["reason_energy_j"]
    reason_tokens = df["base_total_tokens"] + df["reason_total_tokens"]

    retrieve_latency = (
        df["base_latency_ms"] + df["retrieve_total_action_latency_ms"]
    )
    # Current retrieve_energy_j covers generation-side GPU energy.
    retrieve_energy = df["base_energy_j"] + df["retrieve_energy_j"]
    retrieve_tokens = df["base_total_tokens"] + df["retrieve_total_tokens"]

    print(
        f"{'STOP':<10} "
        f"tokens={stop_tokens.mean():8.2f}  "
        f"latency={stop_latency.mean():9.2f} ms  "
        f"GPU energy={stop_energy.mean():8.2f} J"
    )
    print(
        f"{'REASON':<10} "
        f"tokens={reason_tokens.mean():8.2f}  "
        f"latency={reason_latency.mean():9.2f} ms  "
        f"GPU energy={reason_energy.mean():8.2f} J"
    )
    print(
        f"{'RETRIEVE':<10} "
        f"tokens={retrieve_tokens.mean():8.2f}  "
        f"latency={retrieve_latency.mean():9.2f} ms  "
        f"GPU energy={retrieve_energy.mean():8.2f} J"
    )

    # ------------------------------------------------------------------
    # 6. THREE-ACTION QUALITY ORACLE
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("6. THREE-ACTION QUALITY ORACLE")
    print("=" * 80)

    # Use F1 as continuous quality for action comparison.
    # Tie-breaking order is based on cheaper incremental action:
    # STOP -> RETRIEVE -> REASON.
    #
    # This is a quality oracle, NOT a deployable policy.
    chosen = []
    oracle_f1 = []
    oracle_em = []
    oracle_latency = []
    oracle_energy = []

    for i, row in df.iterrows():
        candidates = [
            {
                "action": "STOP",
                "f1": row["base_f1"],
                "em": row["base_em"],
                "latency": stop_latency.iloc[i],
                "energy": stop_energy.iloc[i],
                "tie_rank": 0,
            },
            {
                "action": "RETRIEVE",
                "f1": row["retrieve_f1"],
                "em": row["retrieve_em"],
                "latency": retrieve_latency.iloc[i],
                "energy": retrieve_energy.iloc[i],
                "tie_rank": 1,
            },
            {
                "action": "REASON",
                "f1": row["reason_f1"],
                "em": row["reason_em"],
                "latency": reason_latency.iloc[i],
                "energy": reason_energy.iloc[i],
                "tie_rank": 2,
            },
        ]

        # Maximize F1; when F1 is equal, prefer the cheaper expected action order.
        best = sorted(
            candidates,
            key=lambda c: (-c["f1"], c["tie_rank"])
        )[0]

        chosen.append(best["action"])
        oracle_f1.append(best["f1"])
        oracle_em.append(best["em"])
        oracle_latency.append(best["latency"])
        oracle_energy.append(best["energy"])

    chosen = pd.Series(chosen)

    print("Action selection:")
    for action in ["STOP", "REASON", "RETRIEVE"]:
        n = (chosen == action).sum()
        print(f"  {action:<8}: {n:3d} ({pct(n / len(df)):5.1f}%)")

    print(f"\nOracle mean F1:        {np.mean(oracle_f1):.4f}")
    print(f"Oracle mean EM:        {np.mean(oracle_em):.4f}")
    print(f"Oracle mean latency:   {np.mean(oracle_latency):.2f} ms")
    print(f"Oracle mean GPU energy:{np.mean(oracle_energy):.2f} J")

    # ------------------------------------------------------------------
    # 7. RETRIEVAL DIAGNOSTICS
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("7. RETRIEVAL DIAGNOSTICS")
    print("=" * 80)

    print(f"Mean support recall@2: {df['support_recall'].mean():.4f}")

    for recall in sorted(df["support_recall"].dropna().unique()):
        subset = df[df["support_recall"] == recall]
        print(
            f"  Recall={recall:.2f}: "
            f"n={len(subset):3d}, "
            f"RETRIEVE EM={subset['retrieve_em'].mean():.4f}, "
            f"F1={subset['retrieve_f1'].mean():.4f}"
        )

    # ------------------------------------------------------------------
    # 8. IMPORTANT CASE COUNTS
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("8. ROUTING-RELEVANT CASES")
    print("=" * 80)

    base_correct = df["base_em"] == 1
    reason_harms_correct_base = base_correct & (df["reason_em"] < df["base_em"])
    retrieve_harms_correct_base = base_correct & (
        df["retrieve_em"] < df["base_em"]
    )

    base_wrong = df["base_em"] == 0
    reason_repairs = base_wrong & (df["reason_em"] > df["base_em"])
    retrieve_repairs = base_wrong & (df["retrieve_em"] > df["base_em"])

    print(f"BASE already EM-correct:       {base_correct.sum():3d}")
    print(f"REASON harms correct BASE:     {reason_harms_correct_base.sum():3d}")
    print(f"RETRIEVE harms correct BASE:   {retrieve_harms_correct_base.sum():3d}")
    print(f"REASON repairs wrong BASE:     {reason_repairs.sum():3d}")
    print(f"RETRIEVE repairs wrong BASE:   {retrieve_repairs.sum():3d}")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()