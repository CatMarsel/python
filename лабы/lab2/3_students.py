from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd

folder = Path(__file__).resolve().parent

with ZipFile(folder / "students.zip") as archive:
    with archive.open("students_info.xlsx") as file:
        groups = pd.read_excel(file)
    with archive.open("results_ejudge.html") as file:
        scores = pd.read_html(file)[0]

scores = scores.rename(columns={"User": "login", "Solved": "solved"})

for table in [groups, scores]:
    table["login"] = table["login"].astype("string").str.strip()

print("Строк без логина в таблице групп —", groups["login"].isna().sum())
score_logins = scores["login"].dropna()
group_logins = groups["login"].dropna()
print("Повторы логинов в таблице групп —", group_logins.duplicated().sum())
print("Повторы логинов в результатах —", score_logins.duplicated().sum())
print("Есть в деканате, отсутствуют в результатах —", (~group_logins.isin(score_logins)).sum())
print("Есть в результатах, отсутствуют в деканате —", (~score_logins.isin(group_logins)).sum())

data = groups.dropna(subset=["login"]).drop_duplicates("login").merge(
    scores.dropna(subset=["login"]).drop_duplicates("login"), on="login"
)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, group, title in zip(
    axes, ["group_faculty", "group_out"], ["Группы факультета", "Группы по информатике"]
):
    data.groupby(group)["solved"].mean().plot.bar(ax=ax, rot=45)
    ax.set(title=title, xlabel="", ylabel="В среднем решено задач")
    ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(folder / "students.png")

g = pd.to_numeric(data["G"], errors="coerce")
h = pd.to_numeric(data["H"], errors="coerce")
passed = data[(g > 10) | (h > 10)]
print("Прошли больше одного теста в G или H")
print(pd.crosstab(passed["group_faculty"], passed["group_out"]).to_string())
