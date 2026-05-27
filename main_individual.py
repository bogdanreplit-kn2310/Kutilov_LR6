# ============================================
# БЛОК 1: ИМПОРТ БИБЛИОТЕК
# ============================================
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from collections import Counter
import numpy as np

# ============================================
# БЛОК 2: ГЕНЕРАЦИЯ ДАННЫХ (3 параметра по варианту №3)
# ============================================
np.random.seed(42)
n_samples = 200

param1 = np.random.uniform(0, 1, n_samples)
param2 = np.random.uniform(-2, 2, n_samples)
param3_text = np.random.choice(['да', 'нет'], n_samples)
param3 = (param3_text == 'да').astype(int)

M = np.column_stack([param1, param2, param3])
df = pd.DataFrame(M, columns=['var1', 'var2', 'var3'])

print("Первые 5 строк данных:")
print(df.head())
print(f"\nФорма данных: {df.shape}")
print(f"Значения param3: да={sum(param3==1)}, нет={sum(param3==0)}")

# ============================================
# БЛОК 3: ОПРЕДЕЛЕНИЕ ОПТИМАЛЬНОГО КОЛИЧЕСТВА КЛАСТЕРОВ (МЕТОД ЛОКТЯ)
# ============================================
inertias = []
K_range = range(1, 11)

for k in K_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_temp.fit(M)
    inertias.append(kmeans_temp.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Количество кластеров (k)')
plt.ylabel('Инерция')
plt.title('Метод локтя для выбора оптимального k')
plt.grid(False)
plt.savefig('char5.png')
plt.close()
print("\nГрафик метода локтя сохранён как 'char5.png'")

# ============================================
# БЛОК 4: ОБУЧЕНИЕ МОДЕЛИ K-MEANS
# ============================================
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
kmeans.fit(M)

# ============================================
# БЛОК 5: ВЫВОД РЕЗУЛЬТАТОВ В КОНСОЛЬ
# ============================================
print("\n" + "="*50)
print("РЕЗУЛЬТАТЫ КЛАСТЕРИЗАЦИИ")
print("="*50)

print(f"\nМетки кластеров (первые 20): {kmeans.labels_[:20]}")

print("\nКоординаты центроидов:")
for i, center in enumerate(kmeans.cluster_centers_):
    print(f"  Кластер {i}: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}]")

print(f"\nВнутрикластерная сумма квадратов: {kmeans.inertia_:.2f}")
print(f"Количество итераций: {kmeans.n_iter_}")

print("\nРазмер каждого кластера:")
cluster_sizes = Counter(kmeans.labels_)
for cid, size in sorted(cluster_sizes.items()):
    print(f"  Кластер {cid}: {size} точек")

# ============================================
# БЛОК 6: ВИЗУАЛИЗАЦИЯ - диаграмма рассеяния (sns.scatterplot)
# ============================================
plt.figure()
sns.scatterplot(data=df, x="var1", y="var2", hue=kmeans.labels_)
plt.grid(False)
plt.savefig('char6.png')
plt.close()

# ============================================
# БЛОК 7: ВИЗУАЛИЗАЦИЯ - диаграмма рассеяния с центроидами
# ============================================
plt.figure()
sns.scatterplot(data=df, x="var1", y="var2", hue=kmeans.labels_)
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1], 
            marker="X", c="r", s=80, label="centroids")
plt.legend()
plt.grid(False)
plt.savefig('char7.png')
plt.close()

# ============================================
# БЛОК 8: 3D ВИЗУАЛИЗАЦИЯ
# ============================================
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

colors = ['red', 'blue', 'green', 'purple', 'orange']

for i in range(optimal_k):
    cluster_data = M[kmeans.labels_ == i]
    ax.scatter(cluster_data[:, 0], cluster_data[:, 1], cluster_data[:, 2],
               c=colors[i], label=f'Кластер {i}', s=50, alpha=0.7)

ax.scatter(kmeans.cluster_centers_[:, 0], 
           kmeans.cluster_centers_[:, 1], 
           kmeans.cluster_centers_[:, 2],
           c='black', marker='X', s=200, label='Центроиды')

ax.set_xlabel('Параметр 1 [0; 1]')
ax.set_ylabel('Параметр 2 [-2; 2]')
ax.set_zlabel('Параметр 3 (0=нет, 1=да)')
ax.set_title('3D Кластеризация методом K-Means')
ax.legend()

plt.savefig('char8.png')
plt.close()
print("\n3D график сохранён как 'char8.png'")