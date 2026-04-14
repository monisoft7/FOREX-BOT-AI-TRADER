import pandas as pd
import numpy as np

# توليد بيانات تجريبية أكبر (2000 شمعة ساعة)
np.random.seed(42)
dates = pd.date_range('2024-01-01', periods=2000, freq='H')
price = 1.1000
prices = []

for i in range(2000):
    change = np.random.normal(0, 0.0005)
    price += change
    open_p = price
    close_p = price + np.random.normal(0, 0.0003)
    high_p = max(open_p, close_p) + abs(np.random.normal(0, 0.0002))
    low_p = min(open_p, close_p) - abs(np.random.normal(0, 0.0002))
    prices.append([dates[i], open_p, high_p, low_p, close_p])

df = pd.DataFrame(prices, columns=['time', 'open', 'high', 'low', 'close'])
df.to_csv('data.csv', index=False)
print(f"✅ تم إنشاء {len(df)} صف من البيانات في data.csv")