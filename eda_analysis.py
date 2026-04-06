"""Lab 4 — Descriptive Analytics: Student Performance EDA

Conduct exploratory data analysis on the student performance dataset.
Produce distribution plots, correlation analysis, hypothesis tests,
and a written findings report.

Usage:
    python eda_analysis.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def load_and_profile(filepath):
    """Load the dataset and generate a data profile report.

    Args:
        filepath: path to the CSV file (e.g., 'data/student_performance.csv')

    Returns:
        DataFrame: the cleaned dataset

    Side effects:
        Saves a text profile to output/data_profile.txt containing:
        - Shape (rows, columns)
        - Data types for each column
        - Missing value counts per column
        - Descriptive statistics for numeric columns
        - Cleaning decisions
    """
    df = pd.read_csv(filepath)

    missing_counts_before = df.isna().sum()
    missing_pct_before = (df.isna().mean() * 100).round(2)

    if "scholarship" in df.columns:
        df["scholarship"] = df["scholarship"].fillna("Unknown")

    missing_counts_after = df.isna().sum()
    missing_pct_after = (df.isna().mean() * 100).round(2)

    profile_path = os.path.join("output", "data_profile.txt")
    with open(profile_path, "w", encoding="utf-8") as f:
        f.write("DATA PROFILE\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Shape: {df.shape}\n\n")

        f.write("Data Types:\n")
        f.write(df.dtypes.to_string())
        f.write("\n\n")

        f.write("Missing Values Before Cleaning:\n")
        for col in df.columns:
            f.write(
                f"{col}: {missing_counts_before[col]} missing "
                f"({missing_pct_before[col]:.2f}%)\n"
            )
        f.write("\n")

        f.write("Cleaning Decisions:\n")
        f.write(
            "- scholarship: missing values were filled with 'Unknown' "
            "because this is a categorical column and the missing values "
            "could not be safely assumed to mean 'None'.\n"
        )
        f.write("\n")

        f.write("Missing Values After Cleaning:\n")
        for col in df.columns:
            f.write(
                f"{col}: {missing_counts_after[col]} missing "
                f"({missing_pct_after[col]:.2f}%)\n"
            )
        f.write("\n")

        f.write("Descriptive Statistics (Numeric Columns):\n")
        f.write(df.describe().to_string())
        f.write("\n\n")

        f.write("Skewness (Numeric Columns):\n")
        f.write(df.select_dtypes(include=[np.number]).skew().to_string())
        f.write("\n")

    return df


def plot_distributions(df):
    """Create distribution plots for key numeric variables."""
    sns.set_theme(style="whitegrid")

    numeric_cols = ["gpa", "study_hours_weekly", "attendance_pct"]

    for col in numeric_cols:
        plt.figure(figsize=(8, 5))
        sns.histplot(df[col], kde=True)
        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join("output", f"{col}_distribution.png"))
        plt.close()

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x="department", y="gpa")
    plt.title("GPA by Department")
    plt.xlabel("Department")
    plt.ylabel("GPA")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join("output", "gpa_by_department.png"))
    plt.close()

    plt.figure(figsize=(9, 5))
    scholarship_counts = df["scholarship"].value_counts()
    sns.barplot(x=scholarship_counts.index, y=scholarship_counts.values)
    plt.title("Scholarship Distribution")
    plt.xlabel("Scholarship Type")
    plt.ylabel("Count")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join("output", "scholarship_distribution.png"))
    plt.close()


def get_top_correlated_pairs(corr_matrix, top_n=2):
    """Return the top correlated variable pairs excluding self-correlation."""
    corr_pairs = corr_matrix.abs().unstack()
    corr_pairs = corr_pairs[corr_pairs < 1.0]
    corr_pairs = corr_pairs.sort_values(ascending=False)

    top_pairs = []
    seen = set()

    for (var1, var2), corr_value in corr_pairs.items():
        pair_key = tuple(sorted([var1, var2]))
        if pair_key not in seen:
            seen.add(pair_key)
            top_pairs.append((var1, var2, corr_value))
        if len(top_pairs) == top_n:
            break

    return top_pairs


def plot_correlations(df):
    """Analyze and visualize relationships between numeric variables.

    Returns:
        DataFrame: correlation matrix for numeric columns
    """
    numeric_df = df.select_dtypes(include=[np.number]).drop(
        columns=["student_id"], errors="ignore"
    )

    corr_matrix = numeric_df.corr(method="pearson")

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join("output", "correlation_heatmap.png"))
    plt.close()

    top_pairs = get_top_correlated_pairs(corr_matrix, top_n=2)

    for var1, var2, corr_value in top_pairs:
        plt.figure(figsize=(8, 5))
        sns.scatterplot(data=df, x=var1, y=var2)
        plt.title(f"{var1} vs {var2} (r = {corr_value:.2f})")
        plt.xlabel(var1)
        plt.ylabel(var2)
        plt.tight_layout()
        plt.savefig(os.path.join("output", f"scatter_{var1}_vs_{var2}.png"))
        plt.close()

    return corr_matrix


def cohen_d(group1, group2):
    """Compute Cohen's d effect size for two independent groups."""
    mean1 = group1.mean()
    mean2 = group2.mean()

    std1 = group1.std(ddof=1)
    std2 = group2.std(ddof=1)

    n1 = len(group1)
    n2 = len(group2)

    pooled_std = np.sqrt(
        (((n1 - 1) * (std1 ** 2)) + ((n2 - 1) * (std2 ** 2))) / (n1 + n2 - 2)
    )

    return (mean1 - mean2) / pooled_std


def run_hypothesis_tests(df):
    """Run statistical tests to validate observed patterns."""
    results = {}

    gpa_yes = df[df["has_internship"] == "Yes"]["gpa"]
    gpa_no = df[df["has_internship"] == "No"]["gpa"]

    t_stat, t_p = stats.ttest_ind(gpa_yes, gpa_no, equal_var=False)
    d_value = cohen_d(gpa_yes, gpa_no)

    results["internship_ttest"] = {
        "t_statistic": float(t_stat),
        "p_value": float(t_p),
        "cohens_d": float(d_value)
    }

    print("\n--- Hypothesis 1: Internship vs GPA ---")
    print(f"T-statistic: {t_stat:.6f}")
    print(f"P-value: {t_p:.6e}")
    print(f"Cohen's d: {d_value:.6f}")
    if t_p < 0.05:
        print(
            "Interpretation: Students with internships have a statistically "
            "significant difference in GPA, and the observed pattern suggests "
            "higher GPA among internship students."
        )
    else:
        print(
            "Interpretation: No statistically significant GPA difference was "
            "found between students with and without internships."
        )

    contingency_table = pd.crosstab(df["department"], df["scholarship"])
    chi2_stat, chi2_p, dof, expected = stats.chi2_contingency(contingency_table)

    results["dept_scholarship_chi2"] = {
        "chi2_statistic": float(chi2_stat),
        "p_value": float(chi2_p),
        "degrees_of_freedom": int(dof)
    }

    print("\n--- Hypothesis 2: Department vs Scholarship ---")
    print(f"Chi-square statistic: {chi2_stat:.6f}")
    print(f"P-value: {chi2_p:.6f}")
    print(f"Degrees of freedom: {dof}")
    if chi2_p < 0.05:
        print("Interpretation: Scholarship type is significantly associated with department.")
    else:
        print("Interpretation: Scholarship type does not appear to be significantly associated with department.")

    corr_r, corr_p = stats.pearsonr(df["study_hours_weekly"], df["gpa"])
    results["study_hours_gpa_corr_test"] = {
        "correlation": float(corr_r),
        "p_value": float(corr_p)
    }

    print("\n--- Hypothesis 3: Study Hours vs GPA Correlation ---")
    print(f"Pearson r: {corr_r:.6f}")
    print(f"P-value: {corr_p:.6e}")
    if corr_p < 0.05:
        print("Interpretation: The relationship between study hours and GPA is statistically significant.")
    else:
        print("Interpretation: The relationship between study hours and GPA is not statistically significant.")

    return results


def write_findings_report(df, corr_matrix, test_results):
    """Write a markdown findings report summarizing the analysis."""
    findings_path = "FINDINGS.md"

    gpa_skew = df["gpa"].skew()
    study_skew = df["study_hours_weekly"].skew()
    attendance_skew = df["attendance_pct"].skew()

    corr_with_gpa = corr_matrix["gpa"].drop("gpa").sort_values(ascending=False)

    internship_t = test_results["internship_ttest"]["t_statistic"]
    internship_p = test_results["internship_ttest"]["p_value"]
    cohens_d_value = test_results["internship_ttest"]["cohens_d"]

    chi2_stat = test_results["dept_scholarship_chi2"]["chi2_statistic"]
    chi2_p = test_results["dept_scholarship_chi2"]["p_value"]
    chi2_dof = test_results["dept_scholarship_chi2"]["degrees_of_freedom"]

    corr_r = test_results["study_hours_gpa_corr_test"]["correlation"]
    corr_p = test_results["study_hours_gpa_corr_test"]["p_value"]

    with open(findings_path, "w", encoding="utf-8") as f:
        f.write("# FINDINGS\n\n")

        f.write("## Dataset Description\n")
        f.write(f"- Shape: {df.shape[0]} rows × {df.shape[1]} columns\n")
        f.write("- The dataset contains student records including department, semester, course load, study hours, GPA, attendance, internship status, commute time, and scholarship category.\n")
        f.write("- Data quality issue observed: the `scholarship` column contained missing values, which were imputed as `Unknown`.\n")
        f.write("- See `output/data_profile.txt` for the detailed profile.\n\n")

        f.write("## Key Distribution Findings\n")
        f.write(f"- GPA is approximately normally distributed with a slight left skew (skew = {gpa_skew:.3f}), meaning most students cluster around moderate-to-high GPA values, with fewer low-performing cases. See `output/gpa_distribution.png`.\n")
        f.write(f"- Study hours are close to normally distributed with minimal skew (skew = {study_skew:.3f}). Most students study around the mid-range of weekly hours. See `output/study_hours_weekly_distribution.png`.\n")
        f.write(f"- Attendance percentage shows a left-skewed distribution (skew = {attendance_skew:.3f}), indicating most students maintain relatively high attendance. See `output/attendance_pct_distribution.png`.\n")
        f.write("- GPA distributions across departments are very similar. The box plot suggests only small differences in medians and spreads, so department does not appear to be a major differentiator of GPA. See `output/gpa_by_department.png`.\n")
        f.write("- Scholarship categories are relatively balanced after imputing missing values as `Unknown`. See `output/scholarship_distribution.png`.\n\n")

        f.write("## Notable Correlations\n")
        f.write(f"- The strongest correlation with GPA is `study_hours_weekly` (r = {corr_with_gpa['study_hours_weekly']:.3f}), indicating that students who study more tend to earn higher GPAs.\n")
        f.write(f"- Attendance has a very weak relationship with GPA (r = {corr_with_gpa['attendance_pct']:.3f}), and commute time shows essentially no meaningful relationship with GPA (r = {corr_with_gpa['commute_minutes']:.3f}).\n")
        f.write("- Correlation does not imply causation, but the patterns suggest that study effort is the clearest academic-performance signal in this dataset.\n")
        f.write("- See `output/correlation_heatmap.png` and the saved scatter plots in `output/`.\n\n")

        f.write("## Hypothesis Test Results\n")

        f.write("### 1) Internship vs GPA\n")
        f.write("- Test used: Welch's independent-samples t-test\n")
        f.write(f"- Result: t = {internship_t:.3f}, p = {internship_p:.6e}\n")
        f.write(f"- Effect size: Cohen's d = {cohens_d_value:.3f}\n")
        if internship_p < 0.05:
            f.write("- Interpretation: The difference is statistically significant. Students with internships tend to have higher GPAs than those without internships.\n\n")
        else:
            f.write("- Interpretation: The result is not statistically significant. We cannot conclude that internship status is associated with GPA differences.\n\n")

        f.write("### 2) Department vs Scholarship\n")
        f.write("- Test used: Chi-square test of independence\n")
        f.write(f"- Result: chi-square = {chi2_stat:.3f}, p = {chi2_p:.6f}, dof = {chi2_dof}\n")
        if chi2_p < 0.05:
            f.write("- Interpretation: Scholarship type is significantly associated with department.\n\n")
        else:
            f.write("- Interpretation: The result is not statistically significant. Scholarship type appears to be independent of department.\n\n")

        f.write("### 3) Study Hours vs GPA\n")
        f.write("- Test used: Pearson correlation significance test\n")
        f.write(f"- Result: r = {corr_r:.3f}, p = {corr_p:.6e}\n")
        if corr_p < 0.05:
            f.write("- Interpretation: The positive relationship between study hours and GPA is statistically significant.\n\n")
        else:
            f.write("- Interpretation: The relationship is not statistically significant.\n\n")

        f.write("## Three Actionable Recommendations\n")
        f.write("1. **Promote structured study support programs.** Since study hours show the strongest relationship with GPA, the university should consider study workshops, peer-learning groups, and time-management support.\n")
        f.write("2. **Expand or better integrate internship pathways.** Students with internships show significantly higher GPA levels, so connecting more students with internships may support both academic and career development.\n")
        f.write("3. **Monitor low-attendance students early.** Although attendance alone was not strongly correlated with GPA, the distribution shows a smaller group with substantially low attendance. Early intervention may help prevent academic decline in these cases.\n")


def main():
    """Orchestrate the full EDA pipeline."""
    os.makedirs("output", exist_ok=True)

    filepath = os.path.join("data", "student_performance.csv")

    df = load_and_profile(filepath)
    plot_distributions(df)
    corr_matrix = plot_correlations(df)
    test_results = run_hypothesis_tests(df)
    write_findings_report(df, corr_matrix, test_results)

    print("\nEDA completed successfully.")
    print("Outputs saved in the 'output/' directory.")
    print("Findings report saved as FINDINGS.md")


if __name__ == "__main__":
    main()