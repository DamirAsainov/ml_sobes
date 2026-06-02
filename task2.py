import numpy as np
import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt


np.random.seed(42)
dates = pd.date_range(start="2026-05-01", periods=30, freq="D")
# Создаем линейный тренд + случайный шум
values = np.linspace(100, 250, 30) + np.random.normal(0, 10, 30)

df = pd.DataFrame({"ds": dates, "y": values})


model = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
model.fit(df)


future = model.make_future_dataframe(periods=5, freq="D")
forecast = model.predict(future)

print("Прогноз на будущие 5 дней:")
print(forecast[["ds", "yhat"]].tail(5).to_string(index=False, header=["Дата", "Прогноз (Кол-во объектов)"]))


plt.figure(figsize=(10, 6))
plt.plot(df["ds"], df["y"], "ko-", label="Исторические данные")
plt.plot(forecast["ds"].tail(5), forecast["yhat"].tail(5), "ro--", label="Прогноз")
plt.fill_between(
    forecast["ds"].tail(5),
    forecast["yhat_lower"].tail(5),
    forecast["yhat_upper"].tail(5),
    color="r",
    alpha=0.15,
    label="Доверительный интервал",
)
plt.title("Прогнозирование временного ряда на 5 дней")
plt.xlabel("Дата")
plt.ylabel("Количество объектов")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.show()