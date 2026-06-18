import pandas as pd
import random


data = []

for i in range(1500):

    study_hours = random.randint(1, 10)

    attendance = random.randint(50, 100)

    previous_marks = random.randint(30, 95)

    final_marks = int(
        previous_marks * 0.5
        + study_hours * 3
        + attendance * 0.2
        + random.randint(-10, 10)
    )

    final_marks = max(0, min(final_marks, 100))

    result = "Pass" if final_marks >= 40 else "Fail"

    student_name = f"Student_{i+1}"

    data.append([
        student_name,
        study_hours,
        attendance,
        previous_marks,
        final_marks,
        result
    ])

df = pd.DataFrame(
    data,
    columns=[
        "Student Name",
        "Study Hours",
        "Attendance Percentage",
        "Previous Marks",
        "Final Marks",
        "Result"
    ]
)

df.to_csv("data/students.csv", index=False)

print("Dataset created successfully!")
print("Total Students:", len(df))