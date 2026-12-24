import numpy as np
import pandas as pd
rng = np.random.default_rng(67)
A = rng.normal(0, 1, 1000)
B = rng.uniform(-3, 3, 1000)
C = np.concatenate([
    rng.normal(-2, 0.5, 500),
    rng.normal(2, 0.5, 500)
])
rng.shuffle(C)
np.savez("samples.npz", A=A, B=B, C=C)


from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)
df = iris.data.copy()
df.columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]
df["species"] = iris.target.map(
    dict(enumerate(iris.target_names))
)
print("Первые пять строк:")
print(df.head())
print("\nРазмер таблицы:")
print(df.shape)
print("\nТипы столбцов:")
print(df.dtypes)
print("\nКоличество пропусков:")
print(df.isna().sum())
print("\nКоличество растений каждого вида:")
print(df["species"].value_counts())

samples = pd.DataFrame({
    "A": A,
    "B": B,
    "C": C
})
stats = samples.describe().T
stats["range"] = stats["max"] - stats["min"]
stats["IQR"] = stats["75%"] - stats["25%"]
print("\nХарактеристики выборок A, B, C:")
print(stats.round(3).to_string())
iris_stats = df.drop(columns="species").describe().T
iris_stats["range"] = iris_stats["max"] - iris_stats["min"]
iris_stats["IQR"] = iris_stats["75%"] - iris_stats["25%"]
print("\nХарактеристики Iris:")
print(iris_stats.round(3).to_string())
species_stats = df.groupby("species")["petal_length"].agg(
    ["count", "mean", "median", "std"]
)
print("\nДлина лепестка по видам:")
print(species_stats.round(3).to_string())


A_sorted = np.sort(A)
print("\nПервые пять элементов вариационного ряда A:")
print(A_sorted[:5])
print("\nПоследние пять элементов вариационного ряда A:")
print(A_sorted[-5:])
print("\nВыборка с наибольшим стандартным отклонением:")
print(stats["std"].idxmax())
print("\nПризнак Iris с наибольшим IQR:")
print(iris_stats["IQR"].idxmax())



import matplotlib.pyplot as plt
import os

os.makedirs("plots", exist_ok=True)
bins = np.linspace(
    samples.min().min(),
    samples.max().max(),
    21
)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, name in zip(axes, ["A", "B", "C"]):
    data = samples[name]
    ax.hist(data, bins=bins, edgecolor="black")
    ax.axvline(data.mean(), color="red", label="Среднее")
    ax.axvline(data.median(), color="green", linestyle="--", label="Медиана")
    ax.set_title(f"Выборка {name}")
    ax.set_xlabel("Значение")
    ax.set_ylabel("Число наблюдений")
    ax.legend()
fig.suptitle("Гистограммы синтетических данных")
plt.tight_layout()
plt.savefig("plots/histograms.png")
plt.close()


fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, n_bins in zip(axes, [5, 15, 40]):
    ax.hist(C, bins=n_bins,
            range=(C.min(), C.max()),
            edgecolor="black")
    ax.set_title(f"{n_bins} интервалов")
    ax.set_xlabel("Значение")
    ax.set_ylabel("Число наблюдений")
    ax.set_xlim(C.min(), C.max())
fig.suptitle("Влияние количества интервалов")
plt.tight_layout()
plt.savefig("plots/histogram_bins.png")
plt.close()


counts = df["species"].value_counts()
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(counts.index, counts.values)
for bar, count in zip(bars, counts.values):
    percent = count / len(df) * 100
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        count + 1,
        f"{count} ({percent:.1f}%)",
        ha="center"
    )
ax.set_title("Количество растений каждого вида")
ax.set_xlabel("Вид ириса")
ax.set_ylabel("Число растений")
ax.set_ylim(0, 60)
plt.tight_layout()
plt.savefig("plots/species_counts.png")
plt.close()


species_names = iris.target_names
groups = [
    df.loc[df["species"] == name, "petal_length"]
    for name in species_names
]
fig, ax = plt.subplots(figsize=(8, 5))
ax.boxplot(groups, tick_labels=species_names, whis=1.5)
ax.set_title("Распределение длины лепестков по видам")
ax.set_xlabel("Вид ириса")
ax.set_ylabel("Длина лепестка, см")
plt.tight_layout()
plt.savefig("plots/boxplot.png")
plt.close()

fig, ax = plt.subplots(figsize=(8, 6))
for name in species_names:
    group = df[df["species"] == name]
    ax.scatter(
        group["petal_length"],
        group["petal_width"],
        label=name
    )
ax.set_title("Связь длины и ширины лепестков")
ax.set_xlabel("Длина лепестка, см")
ax.set_ylabel("Ширина лепестка, см")
ax.legend()
plt.tight_layout()
plt.savefig("plots/scatter.png")
plt.close()

import plotly.express as px
corr = df.drop(columns="species").corr(method="pearson")
print("\nКорреляционная матрица:")
print(corr.round(2).to_string())
fig = px.imshow(
    corr,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    title="Корреляционная матрица Iris"
)
fig.update_layout(
    xaxis_title="Признак",
    yaxis_title="Признак"
)
fig.write_html(
    "plots/correlation.html",
    include_plotlyjs=True
)


corr_abs = corr.abs()
for name in corr_abs.columns:
    corr_abs.loc[name, name] = 0
pair = corr_abs.stack().idxmax()
print("\nПара с наибольшим модулем корреляции:")
print(pair)
print("Коэффициент корреляции:")
print(round(corr.loc[pair[0], pair[1]], 3))

fig, ax = plt.subplots(figsize=(9, 6))
for name in ["A", "B", "C"]:
    data = np.sort(samples[name])
    n = len(data)
    x = np.r_[samples.min().min() - 0.2, data, samples.max().max() + 0.2]
    y = np.r_[0, np.arange(1, n + 1) / n, 1]
    line, = ax.step(x, y, where="post", label=name)
    ax.axvline(
        np.median(data),
        color=line.get_color(),
        linestyle="--"
    )
ax.axhline(0.5, color="gray", linestyle=":")
ax.set_title("Эмпирические функции распределения A, B, C")
ax.set_xlabel("Значение")
ax.set_ylabel("Доля наблюдений")
ax.legend()
plt.tight_layout()
plt.savefig("plots/ecdf_samples.png")
plt.close()

fig, ax = plt.subplots(figsize=(9, 6))
for name in species_names:
    data = np.sort(df.loc[df["species"] == name, "petal_length"])
    n = len(data)
    x = np.r_[0.8, data, 7.1]
    y = np.r_[0, np.arange(1, n + 1) / n, 1]
    line, = ax.step(x, y, where="post", label=name)
    ax.axvline(
        np.median(data),
        color=line.get_color(),
        linestyle="--"
    )
ax.axhline(0.5, color="gray", linestyle=":")
ax.axvline(4, color="black", linestyle=":", label="4 см")
ax.set_title("Эмпирические функции распределения Iris")
ax.set_xlabel("Длина лепестка, см")
ax.set_ylabel("Доля наблюдений")
ax.legend()
plt.tight_layout()
plt.savefig("plots/ecdf_iris.png")
plt.close()

print("\nДоля растений с длиной лепестка не более 4 см:")
for name in species_names:
    data = df.loc[df["species"] == name, "petal_length"]
    fraction = (data <= 4).mean()
    print(f"{name}: {fraction:.1%}")


fig = px.bar(
    x=counts.index,
    y=counts.values,
    text=[f"{c} ({c / len(df):.1%})" for c in counts.values],
    title="Количество растений каждого вида",
    labels={"x": "Вид ириса", "y": "Число растений"}
)
fig.update_traces(textposition="outside")
fig.update_yaxes(range=[0, 60])
fig.write_html(
    "plots/species_counts.html",
    include_plotlyjs=True
)

fig = px.scatter(
    df,
    x="petal_length",
    y="petal_width",
    color="species",
    title="Связь длины и ширины лепестков",
    labels={
        "petal_length": "Длина лепестка, см",
        "petal_width": "Ширина лепестка, см",
        "species": "Вид ириса"
    }
)
fig.write_html(
    "plots/scatter.html",
    include_plotlyjs=True
)

data = df.loc[
    df["species"] == "versicolor",
    "petal_length"
].to_numpy()
n = len(data)
original_mean = np.mean(data)
original_median = np.median(data)
print("\nИсходная выборка versicolor:")
print("Количество:", n)
print("Среднее:", round(original_mean, 3))
print("Медиана:", round(original_median, 3))

bootstrap_rng = np.random.default_rng(67)
bootstrap_means = []
bootstrap_medians = []
for i in range(1000):
    sample = bootstrap_rng.choice(data, size=n, replace=True)
    bootstrap_means.append(np.mean(sample))
    bootstrap_medians.append(np.median(sample))
bootstrap_stats = pd.DataFrame({
    "mean": bootstrap_means,
    "median": bootstrap_medians
})
bootstrap_stats.to_csv("bootstrap.csv", index=False)
print("\nРезультаты бутстрепа:")
print(bootstrap_stats.head())
print("\nСтандартные отклонения:")
print(bootstrap_stats.std())


fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(bootstrap_means, bins=20, edgecolor="black")
axes[0].axvline(
    original_mean, color="red", label="Исходное среднее"
)
axes[0].set_title("Распределение средних")
axes[0].set_xlabel("Среднее, см")
axes[0].set_ylabel("Число выборок")
axes[0].legend()
axes[1].hist(bootstrap_medians, bins=20, edgecolor="black")
axes[1].axvline(
    original_median, color="red", label="Исходная медиана"
)
axes[1].set_title("Распределение медиан")
axes[1].set_xlabel("Медиана, см")
axes[1].set_ylabel("Число выборок")
axes[1].legend()
for ax in axes:
    ax.set_xlim(
        min(bootstrap_means + bootstrap_medians) - 0.05,
        max(bootstrap_means + bootstrap_medians) + 0.05
    )
fig.suptitle("Бутстреп для versicolor")
plt.tight_layout()
plt.savefig("plots/bootstrap.png")
plt.close()

print("\nИнтерквартильный размах по видам:")
for name in species_names:
    group = df.loc[df["species"] == name, "petal_length"]
    iqr = group.quantile(0.75) - group.quantile(0.25)
    print(f"{name}: {iqr:.3f}")