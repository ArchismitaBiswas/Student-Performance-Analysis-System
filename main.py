from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score



import matplotlib.pyplot as plt
import seaborn as sns


import pandas as pd

# Load dataset
df = pd.read_csv("data/students.csv")

print("\n========== STUDENT PERFORMANCE ANALYSIS ==========\n")

# Average Marks
average_marks = df["Final Marks"].mean()

# Top 10 Students
top_students = df.sort_values(
    by="Final Marks",
    ascending=False
).head(10)

# Weak Students
weak_students = df[df["Final Marks"] < 40]

# Correlation
correlation = df["Attendance Percentage"].corr(
    df["Final Marks"]
)

# Grade Function
def assign_grade(mark):

    if mark >= 90:
        return "A+"

    elif mark >= 80:
        return "A"

    elif mark >= 70:
        return "B"

    elif mark >= 60:
        return "C"

    elif mark >= 40:
        return "D"

    else:
        return "F"


df["Grade"] = df["Final Marks"].apply(assign_grade)

grade_distribution = df["Grade"].value_counts()

# Print Results

print("Average Marks:", round(average_marks, 2))

print("\nTop 10 Students:\n")
print(
    top_students[
        ["Student Name", "Final Marks"]
    ]
)

print("\nNumber of Weak Students:")
print(len(weak_students))

print("\nAttendance vs Marks Correlation:")
print(round(correlation, 2))

print("\nGrade Distribution:\n")
for grade, count in grade_distribution.items():
    print(f"{grade}: {count}")

# Save Report

with open(
    "reports/student_report.txt",
    "w"
) as report:

    report.write(
        "STUDENT PERFORMANCE REPORT\n"
    )

    report.write(
        "==========================\n\n"
    )

    report.write(
        f"Average Marks: {average_marks:.2f}\n\n"
    )

    report.write(
        f"Correlation: {correlation:.2f}\n\n"
    )

    report.write(
        f"Weak Students: {len(weak_students)}\n\n"
    )


    report.write("GRADE DISTRIBUTION\n\n")

    for grade, count in grade_distribution.items():
        report.write(f"{grade}: {count}\n")

    report.write("\n\nTOP 10 STUDENTS\n\n")

    for _, row in top_students.iterrows():
        report.write(
            f"{row['Student Name']} : "
            f"{row['Final Marks']}\n"
        )

print(
    "\nReport Generated Successfully!"
)



#Chart1
plt.figure(figsize=(8,5))

sns.scatterplot(
    x=df["Attendance Percentage"],
    y=df["Final Marks"]
)

plt.title("Attendance vs Final Marks")

plt.savefig(
    "charts/attendance_vs_marks.png"
)

plt.show()


#Chart2
plt.figure(figsize=(8,5))

sns.regplot(
    x=df["Study Hours"],
    y=df["Final Marks"]
)

plt.title("Study Hours vs Final Marks")

plt.savefig(
    "charts/study_hours_vs_marks.png"
)

plt.show()


#Chart3
plt.figure(figsize=(8,5))

grade_distribution.plot(
    kind="bar"
)

plt.title("Grade Distribution")

plt.xlabel("Grade")
plt.ylabel("Number of Students")

plt.savefig(
    "charts/grade_distribution.png"
)

plt.show()


#Chart4
plt.figure(figsize=(8,5))

df["Result"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%"
)

plt.ylabel("")

plt.title("Pass vs Fail")

plt.savefig(
    "charts/pass_fail_distribution.png"
)

plt.show()


#Chart5
plt.figure(figsize=(8,5))

sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.savefig(
    "charts/correlation_heatmap.png"
)

plt.show()


print("\n========== MACHINE LEARNING MODEL ==========\n")

# Features
X = df[
    [
        "Study Hours",
        "Attendance Percentage",
        "Previous Marks"
    ]
]

# Target
y = df["Final Marks"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = LinearRegression()

# Training
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
score = r2_score(y_test, predictions)

print(
    "Model Accuracy (R² Score):",
    round(score, 2)
)