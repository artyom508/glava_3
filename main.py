import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
import kagglehub
import os
import warnings
warnings.filterwarnings('ignore')

# --- ШАГ 1: ЗАГРУЗКА ДАННЫХ ---
print("\n🚀 Шаг 1: Загрузка датасета...")
# Указываем актуальный путь к датасету на Kaggle
path = kagglehub.dataset_download("manandkumar/historical-event-dataset")
print(f"✅ Датасет успешно загружен в: {path}")

# --- ШАГ 2: ЧТЕНИЕ ФАЙЛА ---
print("\n📂 Шаг 2: Чтение файла...")
file_path = os.path.join(path, "historical_events.csv")
df = pd.read_csv(file_path)
print(f"✅ Данные загружены! Количество строк: {df.shape[0]}, Колонок: {df.shape[1]}")
print(df.head())

# --- ШАГ 3: ПОДГОТОВКА ВРЕМЕННОГО РЯДА ---
print("\n🛠️ Шаг 3: Подготовка данных...")
df['Event_Start_Year'] = pd.to_numeric(df['Event_Start_Year'], errors='coerce')
df['Event_End_Year'] = pd.to_numeric(df['Event_End_Year'], errors='coerce')
df['Event_Duration'] = df['Event_End_Year'] - df['Event_Start_Year']

df_clean = df.dropna(subset=['Event_Start_Year', 'Event_Duration']).copy()
print(f"✅ Подготовлено {df_clean.shape[0]} событий для анализа.")
print(df_clean[['Event_Name', 'Event_Start_Year', 'Event_End_Year', 'Event_Duration']].head())

# --- ШАГ 4: СТАТИСТИЧЕСКИЙ АНАЛИЗ ДЛИТЕЛЬНОСТИ СОБЫТИЙ ---
print("\n📊 Шаг 4: Анализ длительности событий...")
duration_stats = df_clean['Event_Duration'].describe()
print(duration_stats)

plt.figure(figsize=(12, 6))
plt.hist(df_clean['Event_Duration'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
plt.title('Распределение длительности исторических событий')
plt.xlabel('Длительность (годы)')
plt.ylabel('Количество событий')
plt.axvline(df_clean['Event_Duration'].mean(), color='red', linestyle='--', label=f'Среднее = {df_clean["Event_Duration"].mean():.2f} года')
plt.axvline(df_clean['Event_Duration'].median(), color='green', linestyle='--', label=f'Медиана = {df_clean["Event_Duration"].median():.2f} года')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig('event_duration_histogram.png')
plt.show()

# --- ШАГ 5: АНАЛИЗ ПРОПУСКОВ И ВЫБРОСОВ ---
print("\n📈 Шаг 5: Анализ пропусков и выбросов...")
print(f"Пропуски в Event_Duration: {df_clean['Event_Duration'].isnull().sum()}")

Q1 = df_clean['Event_Duration'].quantile(0.25)
Q3 = df_clean['Event_Duration'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers_iqr = df_clean[(df_clean['Event_Duration'] < lower_bound) | (df_clean['Event_Duration'] > upper_bound)]
print(f"Количество выбросов по методу IQR: {len(outliers_iqr)} ({len(outliers_iqr)/len(df_clean)*100:.2f}%)")

plt.figure(figsize=(10, 5))
sns.boxplot(data=df_clean, x=df_clean['Event_Duration'])
plt.title('Boxplot для длительности событий')
plt.xlabel('Длительность (годы)')
plt.savefig('event_duration_boxplot.png')
plt.show()

# --- ШАГ 6: АНАЛИЗ ПО ТИПУ СОБЫТИЙ ---
print("\n🏷️ Шаг 6: Анализ по типу событий...")
if 'Event_Type' in df_clean.columns:
    type_counts = df_clean['Event_Type'].value_counts()
    print("Топ-5 типов событий в датасете:")
    print(type_counts.head())
    
    top_events = type_counts.head(3).index
    for event_type in top_events:
        subset = df_clean[df_clean['Event_Type'] == event_type]
        print(f"\nСтатистика для события '{event_type}':")
        print(f"  - Количество: {len(subset)}")
        print(f"  - Средняя длительность: {subset['Event_Duration'].mean():.2f} лет")
        print(f"  - Медианная длительность: {subset['Event_Duration'].median():.2f} лет")
plt.figure(figsize=(10, 5))
type_counts.plot(kind='bar', color='skyblue', edgecolor='black')
plt.title('Частота различных типов исторических событий')
plt.xlabel('Тип события')
plt.ylabel('Количество')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('event_type_frequency.png')
plt.show()

# --- ШАГ 7: АНАЛИЗ ВРЕМЕННОГО РЯДА (ДЕКОМПОЗИЦИЯ И ШУМ) ---
print("\n🎛️ Шаг 7: Анализ шума временного ряда...")
if 'Event_Start_Year' in df_clean.columns:
    time_series = df_clean.groupby('Event_Start_Year').size()
    if len(time_series) > 1:
        try:
            result = seasonal_decompose(time_series, model='additive', period=min(20, len(time_series)//2), extrapolate_trend='freq')
            signal = result.trend + result.seasonal
            noise = result.resid
            snr = 10 * np.log10(signal.var() / noise.var())
            print(f"Отношение сигнал/шум (SNR) = {snr:.2f} дБ")
            if snr > 20:
                print("Оценка SNR: Отлично (шум практически незаметен)")
            elif snr > 10:
                print("Оценка SNR: Хорошо (шум присутствует, но сигнал доминирует)")
            else:
                print("Оценка SNR: Удовлетворительно или плохо (требуется фильтрация)")
            fig, axes = plt.subplots(4, 1, figsize=(12, 10))
            axes[0].plot(time_series, label='Исходный ряд', color='blue')
            axes[0].set_title('Исходный временной ряд (количество событий по годам)')
            axes[0].legend()
            axes[1].plot(result.trend, label='Тренд', color='orange')
            axes[1].set_title('Трендовая компонента')
            axes[1].legend()
            axes[2].plot(result.seasonal, label='Сезонная компонента', color='green')
            axes[2].set_title('Сезонная компонента')
            axes[2].legend()
            axes[3].plot(result.resid, label='Шум', color='red')
            axes[3].set_title('Шумовая компонента (остатки)')
            axes[3].legend()
            plt.tight_layout()
            plt.savefig('time_series_decomposition.png')
            plt.show()
        except Exception as e:
            print(f"Не удалось выполнить декомпозицию: {e}")
    else:
        print("Недостаточно данных для декомпозиции.")
print("\n=== Анализ завершён! Все графики сохранены в папке проекта. ===")