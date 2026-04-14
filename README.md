# AI Forex Bot

بوت تداول فوركس متعدد الطبقات يبدأ دائمًا من `backtest` أو `paper` قبل أي تنفيذ حي.

## الطبقات الموجودة

- تحليل شموع يابانية وأنماط سعرية مثل `hammer` و`engulfing`.
- تحليل متعدد الفريمات بحيث يقرأ فريم التنفيذ مع فريمات أعلى للاتجاه العام.
- نموذج تعلم آلي `XGBoost` لتقدير احتمال الاتجاه.
- حفظ ملف مرجعي للنموذج لكل رمز مع `model registry` محلي.
- مراقبة `model drift` حتى لا يعمل البوت بنموذج أصبح بعيدًا عن خصائص السوق الحالية.
- فلتر أخبار اقتصادي/سياسي قابل للربط مع `TradingEconomics`.
- إدارة مخاطر متكيّفة مع الثقة، الأخبار، التذبذب، والتراجع.
- إدارة صفقة أكثر مرونة عبر `partial take profit` وتحريك الوقف إلى نقطة التعادل بعد الهدف الجزئي.
- يدعم رموز `CFD` مثل الذهب والنفط عندما يوفّر الوسيط بيانات `tick_size / tick_value / contract_size` عبر `MT5`.
- مسار تنفيذ `MetaTrader 5` لكنه مغلق افتراضيًا حتى يتم تفعيل `runtime.live_enabled`.
- طبقة `live readiness` تمنع الإطلاق الحقيقي إذا كانت البيئة أو البيانات أو الأخبار أو الحساب غير جاهزة.
- طبقة `paper track record` تمنع الإطلاق الحقيقي إذا لم يحقق البوت سجلًا تجريبيًا أدنى قبل الانتقال إلى الحقيقي.
- طبقة الجاهزية الحية تتحقق أيضًا من أن الأخبار تعمل فعليًا، وأن آخر نافذة `walk-forward` ناجحة، وأن سجل `paper` يخص نفس الرمز الجاري تداوله حيًا.
- تمت إضافة طبقة `broker-reconciled health` التي تقرأ الصفقات المغلقة من MT5 لتقدير خسارة اليوم وسلسلة الخسائر المتتالية قبل السماح بالدخول الحي.
- باكتيست أكثر واقعية عبر `default spread`, `slippage`, `commission`, وافتراض محافظ عندما يضرب الوقف والهدف داخل نفس الشمعة.

## التشغيل

انسخ الملف [bot_config.example.yaml](/C:/Users/PC/Desktop/mt/bot_config.example.yaml) إلى `bot_config.yaml` وعدّل الإعدادات.

### Backtest

```powershell
python main.py --mode backtest --config bot_config.yaml
```

### Multi-Symbol Research On MT5

```powershell
python main.py --mode backtest --config bot_config.yaml --data-source mt5 --history-bars 3000 --symbols EURUSD,GBPUSD,USDJPY,XAUUSD
```

إذا كان `selector.enabled = true` فسيضيف النظام تحليل `walk-forward` لكل رمز ويخرج لك `approved_symbols` فقط للمرحلة التالية من التجريب.

في وضعي `paper` و`live`:

- الزوج غير المؤهل عبر `walk-forward` يتم حجبه تلقائيًا.
- الدخول خارج جلسات السوق المسموحة يتم حجبه تلقائيًا.
- إذا كان فلتر الأخبار مفعّلًا وفشل مزود الأخبار مع `fail_closed=true` فسيتم منع الدخول تلقائيًا.
- يمكن تشغيل الأخبار مجانًا عبر `guest_mode: true` مع مزود `TradingEconomics`، أو استخدام مفتاح API خاص بك لاحقًا.

يمكن ضبط واقعية الاختبار من قسم `backtest` داخل [bot_config.yaml](/C:/Users/PC/Desktop/mt/bot_config.yaml):

- `default_spread_pips`
- `slippage_pips`
- `round_trip_commission_per_lot`
- `intrabar_exit_assumption`

يمكن ضبط طبقة النموذج من قسم `model`:

- `registry_path`
- `drift_monitor_enabled`
- `drift_lookback_rows`
- `max_feature_zscore`
- `max_drifted_features`

ويمكن ضبط الأهداف الجزئية من قسم `risk`:

- `partial_take_profit_enabled`
- `partial_take_profit_r_multiple`
- `partial_take_profit_fraction`

### Paper Analysis Cycle

```powershell
python main.py --mode paper --config bot_config.yaml
```

### Persistent Paper Session

لتشغيل جلسة ديمو مستمرة تحفظ الحالة والقرارات:

```powershell
python main.py --mode paper --config bot_config.yaml --data-source mt5 --symbols EURUSD --paper-loop --paper-cycles 10 --paper-sleep-seconds 60
```

الملفات الناتجة:

- حالة الجلسة في [logs/paper_state.json](/C:/Users/PC/Desktop/mt/logs/paper_state.json)
- سجل القرارات والصفقات في [logs/paper_journal.jsonl](/C:/Users/PC/Desktop/mt/logs/paper_journal.jsonl)
- تتبع التنفيذ في [logs/bot_trace.log](/C:/Users/PC/Desktop/mt/logs/bot_trace.log)

ملف `paper_state.json` يحفظ الآن:

- الرصيد الحالي وأعلى رصيد
- إحصاءات تراكمية للجلسة
- إحصاءات لكل رمز
- آخر التنبيهات عند فتح أو إغلاق الصفقات

في `paper/live` يعتمد النظام الآن آخر شمعة مغلقة فقط عند استخدام `MT5` حتى لا يعيد اتخاذ القرار على شمعة ما زالت تتكوّن.
وعند تشغيل رمز واحد مع `runtime.paper_symbol_scoped_paths = true` يتم إنشاء ملفات `paper` مستقلة لهذا الرمز تلقائيًا مثل `paper_state.usdjpy.json` حتى لا يختلط سجل الأزواج المختلفة.

### Live

```powershell
python main.py --mode live --config bot_config.yaml
```

### Live Readiness Report

لفحص الجاهزية الحية بدون إرسال أي أوامر:

```powershell
python main.py --mode live --config bot_config.yaml --live-readiness-report
```

لن يتم إرسال أي صفقة حقيقية إلا إذا كان:

- `runtime.mode = live`
- `runtime.live_enabled = true`
- تم تكوين MT5 بشكل صحيح
- خرجت طبقة الإشارة وطبقة المخاطر بخطة تداول صالحة
- نجحت طبقة `live_readiness` ولم ترجع `blocking_issues`
- تحققت شروط `paper track record` مثل عدد الصفقات، `profit_factor`, و`win_rate` حسب إعدادات `live_readiness`
- كان مزود الأخبار عاملًا فعليًا وقت القرار، وليس فقط `enabled=true`
- كان تقرير `model_drift` ضمن الحدود الآمنة، وإلا يتم إيقاف الدخول الحي
- ظل الرمز الحالي مؤهلًا عبر `walk-forward` ونجحت آخر نافذة حديثة
- كان سجل `paper` خاصًا بنفس الرمز إذا فعّلت `require_symbol_specific_paper_track_record`
- لم تتجاوز خسارة اليوم الفعلية المستخرجة من صفقات الوسيط حد `max_daily_drawdown`
- لم تتجاوز سلسلة الخسائر الفعلية المستخرجة من صفقات الوسيط حد `max_consecutive_losses`

في `live` يحتفظ النظام الآن بحالة الجلسة في [logs/live_state.json](/C:/Users/PC/Desktop/mt/logs/live_state.json) ويقوم بإدارة المراكز المفتوحة لنفس `magic` قبل التفكير في فتح مراكز جديدة.
كما يسجل قرارات ومنع الفتح وتحديثات الحماية في [logs/live_journal.jsonl](/C:/Users/PC/Desktop/mt/logs/live_journal.jsonl).
كما يحفظ ملف النموذج المرجعي لكل رمز في مسار مثل [logs/model_registry.usdjpy.json](/C:/Users/PC/Desktop/mt/logs/model_registry.usdjpy.json) عند تشغيل التحليل أو الـ`paper` أو الـ`backtest`.

## MT5

تم بناء التكامل اعتمادًا على توثيق MQL5 الرسمي لوظائف `initialize`, `copy_rates_from_pos`, و`order_send`:

- [initialize](https://www.mql5.com/en/docs/python_metatrader5/mt5initialize_py)
- [copy_rates_from_pos](https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesfrompos_py)
- [order_send](https://www.mql5.com/en/docs/python_metatrader5/mt5ordersend_py)

## الأخبار

فلتر الأخبار يستخدم `TradingEconomics` عند التفعيل ووجود مفتاح API:

- [TradingEconomics API Docs](https://docs.tradingeconomics.com/)
- [Economic Calendar](https://docs.tradingeconomics.com/economic_calendar/snapshot/)

## ملاحظات مهمة

- هذا المشروع أساس احترافي للتجريب والتطوير، وليس ضمانًا للربحية.
- أي نتائج `backtest` يجب اعتبارها تقديرية فقط.
- اترك `runtime.live_enabled = false` حتى تنهي فترة كافية على `paper` وتتحقق من سلوك `MT5` التاريخي والتنفيذي على جهازك ووسيطك.
- قبل الانتقال إلى الحقيقي، شغّل فترة كافية على حساب تجريبي وراقب الانزلاق، السبريد، وفترات الأخبار.
- إذا أردت تداول النفط، ضع رمز وسيطك الفعلي في `data.symbol` أو `data.symbol_aliases` مثل `USOIL` أو `XTIUSD` أو `WTICOUSD`، والنظام سيحاول مطابقته تلقائيًا داخل `MT5`.
