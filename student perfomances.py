
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Create sample student dataset
data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 3,
                    4, 5, 6, 7, 8, 1, 3, 5, 7, 9,
                    2, 4, 6, 8, 10],
    "Attendance": [50, 55, 60, 65, 70, 75, 80, 90, 50, 65,
                   70, 75, 80, 85, 95, 40, 60, 80, 90, 95,
                   55, 70, 85, 90, 98],
    "Previous_Score": [40, 45, 50, 55, 60, 65, 70, 80, 45, 50,
                       55, 60, 65, 75, 85, 35, 50, 65, 75, 90,
                       45, 60, 70, 85, 95],
    "Final_Score": [35, 40, 48, 52, 60, 68, 75, 88, 42, 48,
                    55, 62, 70, 78, 90, 30, 48, 65, 80, 95,
                    40, 58, 72, 88, 98]
}

df = pd.DataFrame(data)

# Save dataset
df.to_csv("student_data.csv", index=False)

print("Student Dataset:")
print(df.head())

# 2. Select input and output
X = df[["Study_Hours", "Attendance", "Previous_Score"]]
y = df["Final_Score"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Train machine learning model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluate model
predictions = model.predict(X_test)

print("\nModel Evaluation")
print("Mean Absolute Error:",
      round(mean_absolute_error(y_test, predictions), 2))
print("R2 Score:",
      round(r2_score(y_test, predictions), 2))

# 6. Take student information
print("\n===== STUDENT PERFORMANCE PREDICTION =====")

hours = float(input("Enter daily study hours: "))
attendance = float(input("Enter attendance percentage: "))
previous = float(input("Enter previous exam score: "))

# 7. Validate input
if not (0 <= hours <= 24):
    print("Study hours must be between 0 and 24.")

elif not (0 <= attendance <= 100):
    print("Attendance must be between 0 and 100.")

elif not (0 <= previous <= 100):
    print("Previous score must be between 0 and 100.")

else:
    student = pd.DataFrame([{
        "Study_Hours": hours,
        "Attendance": attendance,
        "Previous_Score": previous
    }])

    # 8. Predict final score
    result = model.predict(student)[0]

    result = np.clip(result, 0, 100)

    print("\n===== PREDICTION RESULT =====")
    print("Predicted Final Score:", round(result, 2), "/ 100")

    if result >= 75:
        print("Performance: Excellent")

    elif result >= 60:
        print("Performance: Good")

    elif result >= 40:
        print("Performance: Average")

    else:
        print("Performance: Needs Improvement")
