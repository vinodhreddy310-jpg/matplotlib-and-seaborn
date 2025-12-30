import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# LOAD DATA (AUTO-DETECT SEPARATOR)
df = pd.read_csv("Train.csv", sep=None, engine="python")
df.columns = df.columns.str.strip()

print("Columns:", df.columns.tolist())

# CLEANING
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna("S")
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# 1. Survival Distribution (Matplotlib)
survival_by_class = df.groupby("Pclass")["Survived"].mean()

plt.figure()
plt.bar(survival_by_class.index, survival_by_class.values)
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.title("Survival Rate by Passenger Class")
plt.show()

# 2. Gender Survival (Seaborn Countplot)
plt.figure()
sns.countplot(x="Sex", hue="Survived", data=df,
              palette=sns.color_palette("pastel"),
              order=["male", "female"])
plt.title("Survival Count by Gender")
plt.show()

# 3. Age Distribution (Histogram)
plt.figure()
plt.hist(df["Age"], bins=20, alpha=0.5, label="All")
plt.hist(df[df["Survived"] == 1]["Age"], bins=20, color="red", alpha=0.7, label="Survived")
plt.legend()
plt.title("Age Distribution")
plt.show()

# 4. Embarked vs Survival (Pointplot)
plt.figure()
sns.pointplot(x="Embarked", y="Survived", data=df, ci=68)
plt.title("Survival Rate by Embarkation Port")
plt.show()


# 5. Fare vs Survival (Scatter)

plt.figure()
plt.scatter(df["Fare"], df["Survived"],
            c=df["Survived"], cmap="RdYlGn", alpha=0.6)
plt.colorbar(label="Survived")
plt.ylim(-0.1, 1.1)
plt.xlabel("Fare")
plt.ylabel("Survived")
plt.title("Fare vs Survival")
plt.show()

# 6. Cabin Class vs Survival (Catplot)
sns.catplot(
    x="Pclass",
    y="Survived",
    hue="Sex",
    kind="bar",
    data=df
)
plt.title("Survival by Class and Gender")
plt.show()

# 7. Age vs Survival (Violin Plot)
df["SurvivalLabel"] = df["Survived"].map({0: "No", 1: "Yes"})

plt.figure()
sns.violinplot(x="SurvivalLabel", y="Age", data=df, inner="quartile")
plt.title("Age Distribution by Survival")
plt.show()

# 8. Correlation Heatmap

plt.figure()
sns.heatmap(
    df[["Age", "Fare", "Pclass", "Survived"]].corr(),
    annot=True,
    cmap="RdYlGn"
)
plt.title("Correlation Heatmap")
plt.show()

# 9. Survival by Family Size (Grouped Bar
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

family_survival = df.groupby("FamilySize")["Survived"].mean()

plt.figure()
plt.bar(family_survival.index, family_survival.values)
plt.xlabel("Family Size")
plt.ylabel("Survival Rate")
plt.title("Survival Rate by Family Size")
plt.show()

print("\n ALL PLOTS GENERATED SUCCESSFULLY")
