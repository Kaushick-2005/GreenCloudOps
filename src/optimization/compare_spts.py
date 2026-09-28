"""
GreenCloudOps - CA-SPTS vs Static-SPTS Comparison

Purpose:
    Compare context-adaptive CA-SPTS against fixed-weight Static-SPTS
    using the SAME controlled experiment observations.

This script does NOT tune either method.

Outputs:
    results/metrics/spts_comparison.csv
"""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CA_FILE = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "ca_spts_controlled_results.csv"
)

STATIC_FILE = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "static_spts_results.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "spts_comparison.csv"
)


def load_selected(path, method):

    df = pd.read_csv(path)

    selected = df[
        df["Selected"] == True
    ].copy()

    if selected.empty:
        raise ValueError(
            f"No selected recommendations found in {path}"
        )

    selected["Timestamp"] = pd.to_datetime(
        selected["Timestamp"]
    )

    selected = selected.sort_values(
        "Timestamp"
    )

    selected["Method"] = method

    return selected


def main():

    print("=" * 70)
    print("GreenCloudOps - CA-SPTS vs Static-SPTS")
    print("=" * 70)

    if not CA_FILE.exists():
        raise FileNotFoundError(
            f"Missing CA-SPTS file:\n{CA_FILE}"
        )

    if not STATIC_FILE.exists():
        raise FileNotFoundError(
            f"Missing Static-SPTS file:\n{STATIC_FILE}"
        )

    ca = load_selected(
        CA_FILE,
        "CA-SPTS",
    )

    static = load_selected(
        STATIC_FILE,
        "Static-SPTS",
    )

    print(
        f"\nCA-SPTS selected observations: "
        f"{len(ca)}"
    )

    print(
        f"Static-SPTS selected observations: "
        f"{len(static)}"
    )

    # ---------------------------------------------------------------
    # Select comparable columns
    # ---------------------------------------------------------------

    ca_columns = [
        "Timestamp",
        "Context",
        "Candidate",
        "Observed_CPU_m",
        "Recommended_CPU_m",
    ]

    static_columns = [
        "Timestamp",
        "Context",
        "Candidate",
        "Observed_CPU_m",
        "Recommended_CPU_m",
    ]

    ca = ca[ca_columns].rename(
        columns={
            "Context": "CA_Context",
            "Candidate": "CA_Candidate",
            "Observed_CPU_m": "CA_Observed_CPU_m",
            "Recommended_CPU_m": "CA_Recommended_CPU_m",
        }
    )

    static = static[static_columns].rename(
        columns={
            "Context": "Static_Context",
            "Candidate": "Static_Candidate",
            "Observed_CPU_m": "Static_Observed_CPU_m",
            "Recommended_CPU_m": "Static_Recommended_CPU_m",
        }
    )

    # ---------------------------------------------------------------
    # Merge by timestamp
    # ---------------------------------------------------------------

    comparison = pd.merge(
        ca,
        static,
        on="Timestamp",
        how="inner",
    )

    if comparison.empty:
        raise RuntimeError(
            "No matching timestamps between CA-SPTS "
            "and Static-SPTS."
        )

    print(
        f"Matched observations: "
        f"{len(comparison)}"
    )

    # ---------------------------------------------------------------
    # Recommendation comparison
    # ---------------------------------------------------------------

    comparison["Same_Candidate"] = (
        comparison["CA_Candidate"]
        ==
        comparison["Static_Candidate"]
    )

    comparison["Same_CPU_Allocation"] = (
        comparison["CA_Recommended_CPU_m"]
        ==
        comparison["Static_Recommended_CPU_m"]
    )

    comparison["CPU_Allocation_Difference_m"] = (
        comparison["CA_Recommended_CPU_m"]
        -
        comparison["Static_Recommended_CPU_m"]
    )

    comparison["Absolute_CPU_Difference_m"] = (
        comparison[
            "CPU_Allocation_Difference_m"
        ].abs()
    )

    # ---------------------------------------------------------------
    # Context consistency
    # ---------------------------------------------------------------

    comparison["Same_Context"] = (
        comparison["CA_Context"]
        ==
        comparison["Static_Context"]
    )

    # ---------------------------------------------------------------
    # Candidate transition
    # ---------------------------------------------------------------

    comparison["Candidate_Transition"] = (
        comparison["Static_Candidate"]
        + " -> "
        + comparison["CA_Candidate"]
    )

    # ---------------------------------------------------------------
    # Save detailed comparison
    # ---------------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ---------------------------------------------------------------
    # Overall summary
    # ---------------------------------------------------------------

    total = len(comparison)

    same_candidate = (
        comparison["Same_Candidate"].sum()
    )

    different_candidate = (
        total - same_candidate
    )

    same_cpu = (
        comparison["Same_CPU_Allocation"].sum()
    )

    different_cpu = (
        total - same_cpu
    )

    candidate_change_pct = (
        different_candidate
        / total
        * 100
    )

    cpu_change_pct = (
        different_cpu
        / total
        * 100
    )

    mean_ca_cpu = (
        comparison["CA_Recommended_CPU_m"]
        .mean()
    )

    mean_static_cpu = (
        comparison["Static_Recommended_CPU_m"]
        .mean()
    )

    mean_difference = (
        comparison[
            "CPU_Allocation_Difference_m"
        ].mean()
    )

    mean_absolute_difference = (
        comparison[
            "Absolute_CPU_Difference_m"
        ].mean()
    )

    # ---------------------------------------------------------------
    # Print overall results
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)
    print("OVERALL COMPARISON")
    print("=" * 70)

    print(
        f"\nSame candidate: "
        f"{same_candidate}/{total}"
    )

    print(
        f"Different candidate: "
        f"{different_candidate}/{total}"
    )

    print(
        f"Candidate change rate: "
        f"{candidate_change_pct:.2f}%"
    )

    print(
        f"\nSame CPU allocation: "
        f"{same_cpu}/{total}"
    )

    print(
        f"Different CPU allocation: "
        f"{different_cpu}/{total}"
    )

    print(
        f"CPU allocation change rate: "
        f"{cpu_change_pct:.2f}%"
    )

    print(
        f"\nMean Static-SPTS allocation: "
        f"{mean_static_cpu:.2f}m"
    )

    print(
        f"Mean CA-SPTS allocation: "
        f"{mean_ca_cpu:.2f}m"
    )

    print(
        f"Mean CA-SPTS - Static-SPTS: "
        f"{mean_difference:.2f}m"
    )

    print(
        f"Mean absolute allocation difference: "
        f"{mean_absolute_difference:.2f}m"
    )

    # ---------------------------------------------------------------
    # Context comparison
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)
    print("COMPARISON BY CONTEXT")
    print("=" * 70)

    context_rows = []

    for context in sorted(
        comparison["CA_Context"].unique()
    ):

        subset = comparison[
            comparison["CA_Context"]
            == context
        ]

        context_rows.append(
            {
                "Context": context,
                "Observations": len(subset),
                "Same_Candidate": int(
                    subset["Same_Candidate"].sum()
                ),
                "Different_Candidate": int(
                    (~subset["Same_Candidate"]).sum()
                ),
                "Change_Rate_pct": (
                    (~subset["Same_Candidate"]).mean()
                    * 100
                ),
                "Static_Mean_CPU_m": (
                    subset[
                        "Static_Recommended_CPU_m"
                    ].mean()
                ),
                "CA_Mean_CPU_m": (
                    subset[
                        "CA_Recommended_CPU_m"
                    ].mean()
                ),
                "Mean_CPU_Difference_m": (
                    subset[
                        "CPU_Allocation_Difference_m"
                    ].mean()
                ),
            }
        )

    context_summary = pd.DataFrame(
        context_rows
    )

    print(
        context_summary.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------------
    # Candidate transition matrix
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)
    print("CANDIDATE TRANSITIONS")
    print("=" * 70)

    transitions = pd.crosstab(
        comparison["Static_Candidate"],
        comparison["CA_Candidate"],
    )

    print(
        transitions.to_string()
    )

    # ---------------------------------------------------------------
    # Changed recommendations only
    # ---------------------------------------------------------------

    changed = comparison[
        ~comparison["Same_Candidate"]
    ].copy()

    print("\n" + "=" * 70)
    print("CHANGED RECOMMENDATIONS")
    print("=" * 70)

    if changed.empty:

        print(
            "\nNo candidate selections changed."
        )

    else:

        print(
            changed[
                [
                    "Timestamp",
                    "CA_Context",
                    "Static_Candidate",
                    "CA_Candidate",
                    "Static_Recommended_CPU_m",
                    "CA_Recommended_CPU_m",
                    "CPU_Allocation_Difference_m",
                ]
            ]
            .head(30)
            .to_string(index=False)
        )

    # ---------------------------------------------------------------
    # Context x candidate
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)
    print("STATIC-SPTS CANDIDATES BY CONTEXT")
    print("=" * 70)

    static_context = pd.crosstab(
        comparison["CA_Context"],
        comparison["Static_Candidate"],
    )

    print(
        static_context.to_string()
    )

    print("\n" + "=" * 70)
    print("CA-SPTS CANDIDATES BY CONTEXT")
    print("=" * 70)

    ca_context = pd.crosstab(
        comparison["CA_Context"],
        comparison["CA_Candidate"],
    )

    print(
        ca_context.to_string()
    )

    # ---------------------------------------------------------------
    # Output
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "\nDetailed comparison saved to:"
    )

    print(
        f"  {OUTPUT_FILE}"
    )

    print(
        "\nComparison completed successfully."
    )


if __name__ == "__main__":
    main()
