import matplotlib.pyplot as plt

# Функциональный блок 1: Импорт библиотек - подключение модуля matplotlib для визуализации
fig, ax = plt.subplots()
ax.plot([1, 2, 3, 4], [1, 4, 2, 5])
plt.ylabel('some numbers')
plt.savefig('test.png')
plt.clf()

# Функциональный блок 2: Импорт библиотек - подключение модулей для генерации данных и работы с DataFrame
from sklearn.datasets import make_blobs
import pandas as pd

# Функциональный блок 3: Генерация данных - создание синтетического набора данных для кластеризации
dataset, classes = make_blobs(n_samples=200, n_features=2,
    centers=4, cluster_std=0.5, random_state=0)
df = pd.DataFrame(dataset, columns=['var1', 'var2'])
print(df.head(2))

# Функциональный блок 4: Импорт библиотек - подключение модулей для метода локтя
from sklearn.cluster import KMeans

# Функциональный блок 5: Метод локтя - определение оптимального количества кластеров (ручная реализация)
inertias = []
for k in range(1, 13):
    kmeans = KMeans(n_clusters=k, random_state=0)
    kmeans.fit(dataset)
    inertias.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 13), inertias, marker='o')
plt.xlabel('Количество кластеров k')
plt.ylabel('Инерция')
plt.title('Метод локтя для определения оптимального k')
plt.savefig('chart2.png')
plt.clf()

# Функциональный блок 6: Обучение финальной модели - с оптимальным количеством кластеров (k=4)
kmeans = KMeans(n_clusters=4, init='k-means++', random_state=0).fit(dataset)

# Функциональный блок 7: Вывод результатов в консоль
print(kmeans.labels_)
print(kmeans.cluster_centers_)
print(kmeans.inertia_)
print(kmeans.n_iter_)

# Функциональный блок 8: Импорт библиотек - подключение Counter для подсчёта
from collections import Counter
print(Counter(kmeans.labels_))

# Функциональный блок 9: Импорт библиотек - подключение seaborn для визуализации
import seaborn as sns

# Функциональный блок 10: Визуализация - построение диаграммы рассеяния кластеров
sns.scatterplot(data=df, x="var1", y="var2", hue=kmeans.labels_)
plt.savefig('char3.png')

# Функциональный блок 11: Визуализация - построение кластеров с центроидами
plt.clf()
sns.scatterplot(data=df, x="var1", y="var2", hue=kmeans.labels_)
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1], 
            marker="X", c="r", s=80, label="centroids")
plt.legend()
plt.savefig('char4.png')