import re
from pathlib import Path

import pandas as pd
from langchain_ollama import ChatOllama

DATA_FILE = Path(__file__).with_name("student_marks.csv")
MARK_COLUMNS = ["Python", "Java", "DBMS", "AI"]
ATTENDANCE_COLUMN = "Attendance_Percentage"

df = pd.read_csv(DATA_FILE)
missing_columns = [
    column
    for column in ["Student_ID", "Student_Name", *MARK_COLUMNS, ATTENDANCE_COLUMN]
    if column not in df.columns
]
if missing_columns:
    raise ValueError(f"CSV is missing required columns: {', '.join(missing_columns)}")

df[MARK_COLUMNS + [ATTENDANCE_COLUMN]] = df[
    MARK_COLUMNS + [ATTENDANCE_COLUMN]
].apply(pd.to_numeric, errors="raise")


def find_student(question):
    for _, row in df.iterrows():
        for column in ("Student_ID", "Student_Name"):
            value = str(row[column])
            if re.search(rf"(?<!\w){re.escape(value)}(?!\w)", question, re.IGNORECASE):
                return row
    return None


def answer_calculation(question):
    lowered = question.casefold()
    student = find_student(question)
    subject = next(
        (
            column
            for column in MARK_COLUMNS
            if re.search(rf"\b{re.escape(column.casefold())}\b", lowered)
        ),
        None,
    )
    attendance = bool(re.search(r"\battend(?:ance|ence)\b", lowered))
    average = bool(re.search(r"\b(avg|average|mean)\b", lowered))
    total = bool(re.search(r"\b(total|sum)\b", lowered))
    each_student = bool(
        re.search(r"\b(each|every|all)\s+students?\b", lowered)
    )
    threshold_match = re.search(
        r"\b(?P<phrase>at or below|at most|no more than|below|under|less than|"
        r"at or above|at least|no less than|above|over|more than)\s*"
        r"(?P<value>\d+(?:\.\d+)?)\s*%?"
        r"|(?P<symbol><=|>=|<|>)\s*(?P<symbol_value>\d+(?:\.\d+)?)\s*%?",
        lowered,
    )

    filter_column = ATTENDANCE_COLUMN if attendance else subject
    if filter_column is not None and threshold_match:
        phrase = threshold_match.group("phrase")
        symbol = threshold_match.group("symbol")
        threshold = float(
            threshold_match.group("value")
            or threshold_match.group("symbol_value")
        )
        operator = {
            "below": "<",
            "under": "<",
            "less than": "<",
            "at or below": "<=",
            "at most": "<=",
            "no more than": "<=",
            "above": ">",
            "over": ">",
            "more than": ">",
            "at or above": ">=",
            "at least": ">=",
            "no less than": ">=",
        }.get(phrase, symbol)
        values = df[filter_column]
        if operator == "<":
            matches = values < threshold
        elif operator == "<=":
            matches = values <= threshold
        elif operator == ">":
            matches = values > threshold
        else:
            matches = values >= threshold

        suffix = "%" if attendance else ""
        column_label = "Attendance" if attendance else f"{filter_column} marks"
        condition = (
            f"{phrase} {threshold:g}{suffix}"
            if phrase
            else f"{symbol} {threshold:g}{suffix}"
        )
        matched_students = df.loc[
            matches, ["Student_ID", "Student_Name", filter_column]
        ]
        if matched_students.empty:
            return f"No students have {column_label.lower()} {condition}."
        records = "\n".join(
            f"{row['Student_Name']} ({row['Student_ID']}): "
            f"{row[filter_column]:g}{suffix}"
            for _, row in matched_students.iterrows()
        )
        return (
            f"{column_label} {condition} "
            f"({len(matched_students)} students):\n"
            f"{records}"
        )

    count_request = bool(
        re.search(r"\b(how many|number of|count)\b", lowered)
        and re.search(r"\bstudents?\b", lowered)
        and not re.search(
            r"\b(scored|got|with|above|below|over|under|at least|more than|"
            r"less than|higher than|lower than)\b",
            lowered,
        )
    )

    if count_request:
        return f"There are {len(df)} students in the CSV."

    if student is not None:
        name = student["Student_Name"]
        if subject is not None:
            return f"{name}'s {subject} mark is {student[subject]:g}."
        if attendance:
            return f"{name}'s attendance is {student[ATTENDANCE_COLUMN]:g}%."
        if total:
            marks_total = student[MARK_COLUMNS].sum()
            return f"{name}'s total marks are {marks_total:g} out of 400."
        if average:
            marks_average = student[MARK_COLUMNS].mean()
            return f"{name}'s average mark is {marks_average:.2f} out of 100."
        marks = ", ".join(
            f"{column}: {student[column]:g}" for column in MARK_COLUMNS
        )
        return (
            f"{name} ({student['Student_ID']}): {marks}, "
            f"Attendance: {student[ATTENDANCE_COLUMN]:g}%."
        )

    if each_student and (average or total):
        if average:
            values = df[MARK_COLUMNS].mean(axis=1)
        else:
            values = df[MARK_COLUMNS].sum(axis=1)
        return "\n".join(
            f"{row['Student_Name']}: {value:.2f}"
            if average
            else f"{row['Student_Name']}: {value:g}"
            for (_, row), value in zip(df.iterrows(), values)
        )

    if average:
        if attendance:
            return (
                f"Average attendance is "
                f"{df[ATTENDANCE_COLUMN].mean():.2f}%."
            )
        if subject is not None:
            return f"Average {subject} mark is {df[subject].mean():.2f}."
        subject_averages = ", ".join(
            f"{column}: {df[column].mean():.2f}" for column in MARK_COLUMNS
        )
        overall_average = df[MARK_COLUMNS].to_numpy().mean()
        return (
            f"Average marks by subject - {subject_averages}. "
            f"Overall average across all subject marks: {overall_average:.2f}."
        )

    extreme = re.search(
        r"\b(highest|maximum|max|top|best|lowest|minimum|min|bottom|worst)\b",
        lowered,
    )
    if total and extreme is None:
        if attendance:
            return (
                f"Total attendance percentage points: "
                f"{df[ATTENDANCE_COLUMN].sum():g}."
            )
        if subject is not None:
            return f"Total {subject} marks: {df[subject].sum():g}."
        return (
            f"Total marks across all students and subjects: "
            f"{df[MARK_COLUMNS].to_numpy().sum():g} out of {len(df) * 400}."
        )

    if extreme:
        highest = extreme.group(0) in {
            "highest", "maximum", "max", "top", "best"
        }
        column = ATTENDANCE_COLUMN if attendance else subject
        if column is not None:
            values = df[column]
        else:
            values = df[MARK_COLUMNS].sum(axis=1)
            column = "total marks"
        score = values.max() if highest else values.min()
        names = ", ".join(
            f"{row['Student_Name']} ({row['Student_ID']})"
            for _, row in df.loc[values == score].iterrows()
        )
        return (
            f"{names} have the {'highest' if highest else 'lowest'} "
            f"{column}: {score:g}."
        )

    return None


documents = df.astype(str).apply(
    lambda row: " | ".join(
        f"{column}: {row[column]}" for column in df.columns
    ),
    axis=1,
).tolist()


def answer_question(question, llm):
    calculated_answer = answer_calculation(question)
    if calculated_answer is not None:
        return calculated_answer

    prompt = f"""
You are a college student performance assistant.

Answer using only the following student records.
All {len(df)} student records are included below.
Do not estimate counts or calculate values that are not directly provided;
if a calculation is needed, state that it is unavailable.

Student Records:
{chr(10).join(documents)}

Question:
{question}

Instructions:
- Do not invent marks or student names.
- Give clear and simple answers.
- If the information is unavailable, say so.

Answer:
"""
    response = llm.invoke(prompt)
    return response.content


def main():
    print("Student records loaded:", len(df))

    llm = ChatOllama(
        model="llama3.2",
        temperature=0,
    )

    while True:
        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Chatbot: Goodbye!")
            break

        if not question:
            continue

        print("\nChatbot:", answer_question(question, llm))


if __name__ == "__main__":
    main()
