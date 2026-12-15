import csv
from pathlib import Path

import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
teachers = {}
groups = {}
grades = set()

with (folder / "students.csv").open(encoding="utf-8-sig", newline="") as file:
    for teacher, group, grade in csv.reader(file, delimiter=";"):
        grade = int(grade)
        grades.add(grade)
        for table, name in [(teachers, teacher.strip()), (groups, group.strip())]:
            counts = table.setdefault(name, {})
            counts[grade] = counts.get(grade, 0) + 1


def plot_grades(table, title, filename):
    names = sorted(table)
    bottom = [0] * len(names)
    fig, ax = plt.subplots(figsize=(9, 5))
    for grade in sorted(grades):
        values = [table[name].get(grade, 0) for name in names]
        ax.bar(names, values, bottom=bottom, label=str(grade))
        bottom = [a + b for a, b in zip(bottom, values)]

    ax.set(title=title, ylabel="Число студентов")
    ax.tick_params(axis="x", labelrotation=45)
    ax.legend(title="Оценка")
    fig.tight_layout()
    fig.savefig(folder / filename)
    plt.close(fig)


def average(counts):
    return sum(grade * count for grade, count in counts.items()) / sum(counts.values())


plot_grades(teachers, "Оценки по преподавателям", "teachers.png")
plot_grades(groups, "Оценки по группам", "groups.png")

for title, table, choose in [
    ("Преподаватель с наибольшим средним баллом", teachers, max),
    ("Преподаватель с наименьшим средним баллом", teachers, min),
    ("Группа с наименьшим средним баллом", groups, min),
]:
    name = choose(table, key=lambda name: average(table[name]))
    print(f"{title} — {name} ({average(table[name]):.2f})")
