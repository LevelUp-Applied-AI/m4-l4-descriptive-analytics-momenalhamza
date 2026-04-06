# FINDINGS

## Dataset Description
- Shape: 2000 rows × 10 columns
- The dataset contains student records including department, semester, course load, study hours, GPA, attendance, internship status, commute time, and scholarship category.
- Data quality issue observed: the `scholarship` column contained missing values, which were imputed as `Unknown`.
- See `output/data_profile.txt` for the detailed profile.

## Key Distribution Findings
- GPA is approximately normally distributed with a slight left skew (skew = -0.078), meaning most students cluster around moderate-to-high GPA values, with fewer low-performing cases. See `output/gpa_distribution.png`.
- Study hours are close to normally distributed with minimal skew (skew = -0.008). Most students study around the mid-range of weekly hours. See `output/study_hours_weekly_distribution.png`.
- Attendance percentage shows a left-skewed distribution (skew = -0.148), indicating most students maintain relatively high attendance. See `output/attendance_pct_distribution.png`.
- GPA distributions across departments are very similar. The box plot suggests only small differences in medians and spreads, so department does not appear to be a major differentiator of GPA. See `output/gpa_by_department.png`.
- Scholarship categories are relatively balanced after imputing missing values as `Unknown`. See `output/scholarship_distribution.png`.

## Notable Correlations
- The strongest correlation with GPA is `study_hours_weekly` (r = 0.639), indicating that students who study more tend to earn higher GPAs.
- Attendance has a very weak relationship with GPA (r = 0.041), and commute time shows essentially no meaningful relationship with GPA (r = 0.006).
- Correlation does not imply causation, but the patterns suggest that study effort is the clearest academic-performance signal in this dataset.
- See `output/correlation_heatmap.png` and the saved scatter plots in `output/`.

## Hypothesis Test Results
### 1) Internship vs GPA
- Test used: Welch's independent-samples t-test
- Result: t = 14.229, p = 5.276355e-42
- Effect size: Cohen's d = 0.690
- Interpretation: The difference is statistically significant. Students with internships tend to have higher GPAs than those without internships.

### 2) Department vs Scholarship
- Test used: Chi-square test of independence
- Result: chi-square = 17.136, p = 0.376862, dof = 16
- Interpretation: The result is not statistically significant. Scholarship type appears to be independent of department.

### 3) Study Hours vs GPA
- Test used: Pearson correlation significance test
- Result: r = 0.639, p = 2.520745e-230
- Interpretation: The positive relationship between study hours and GPA is statistically significant.

## Three Actionable Recommendations
1. **Promote structured study support programs.** Since study hours show the strongest relationship with GPA, the university should consider study workshops, peer-learning groups, and time-management support.
2. **Expand or better integrate internship pathways.** Students with internships show significantly higher GPA levels, so connecting more students with internships may support both academic and career development.
3. **Monitor low-attendance students early.** Although attendance alone was not strongly correlated with GPA, the distribution shows a smaller group with substantially low attendance. Early intervention may help prevent academic decline in these cases.
