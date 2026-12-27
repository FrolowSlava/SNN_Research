# Реестр экспериментов SNN_Research

## SVHN · шумоустойчивость HOG-SNN B40 · итерация завершена 18.12.2026

[Научный итог](svhn-hog-noise-5net-v1/analysis.md) · [Доклад](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_HOG_Noise.ipynb#noise-talk) · [Регистрация](svhn-hog-noise-5net-v1/manifest.json) · [Протокол](svhn-hog-noise-5net-v1/protocol.md) · [Проверки](svhn-hog-noise-5net-v1/verification.json) · [Метрики](svhn-hog-noise-5net-v1/analysis.json) · [Расширенные данные](svhn-hog-noise-5net-v1/extended.json)

Завершена текущая итерация исследования STDP+All-LTD на MNIST и SVHN. Все пять B40 выбраны после анализа чистой серии и до шумовых проходов. Без дообучения. Проверены 5 чистых, 60 гауссовских и 60 мультипликативных проходов, 37 500 предсказаний на 1 500 разных кадрах, 15 полей, пять состояний и совпадение чистых ответов. Три повтора усреднены внутри сети, затем пять сетей с выборочным SD.

При σ = 0,30 в порядке контроль / гауссовский / мультипликативный шум Macro F1 составила 61,10 ± 9,02 / 27,92 ± 7,24 / 40,95 ± 10,86%, Accuracy 62,47 ± 7,97 / 35,33 ± 1,37 / 45,76 ± 6,19%. Сменилось 51,09 и 41,96% решений. При росте E падает доля спайков цели. Молчания нет. Искажение HOG L1 0,751 и 0,574. На MNIST потери Accuracy 0,36 и 0,56 п.п., индивидуальные ответы только для № 2–5. Это описание двух цепочек обработки. Вклад отдельного компонента не выделен.

[Блокнот](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_HOG_Noise.ipynb) содержит 81 ячейку с нуля. Оглавление анализа в ячейке 14, пассивная проверка в 15, результаты в 16–55, самостоятельный доклад с 24 пунктами в 56–80. Ядро для просмотра не требуется. [Воспроизведение](svhn-hog-noise-5net-v1/reproduce.py) и [рисунки](svhn-hog-noise-5net-v1/render.py) повторно дали побайтное совпадение трёх JSON, отчёта и 35 рисунков. Подготовительные команды относятся к завершённому этапу. Новых запусков нет в согласованном плане.

Серия svhn-hog-noise-5net-v1, PID 10140, 6 процессов, 03:03:07, 125 событий verified_on_disk. [Первичные записи](../checkpoints/svhn-hog-noise-5net-v1/passes/) · [Статус](../checkpoints/svhn-hog-noise-5net-v1/status.json) · [Журнал](../checkpoints/svhn-hog-noise-5net-v1/events.jsonl). SHA-256 манифеста c79b36e1d749fee301cb3af653d06432798f4e4ed73ba2b11868c16932ba0cb6. Для анализа использовать только пассивное чтение. Исходные модули регистрации защищены.

## SVHN · подтверждающая HOG-SNN без шума · исследование завершено 17.12.2026

[Научный анализ](svhn-hog-clean-5x5-v1/analysis.md) · [Числа](svhn-hog-clean-5x5-v1/analysis.json) · [Манифест](svhn-hog-clean-5x5-v1/manifest.json) · [Доклад](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_HOG_Clean.ipynb#clean-talk)

Зафиксированная архитектура B проверена в пяти сериях по пять отдельных обучений на 10/20/30/40/50 кадрах на цифру. Проверены 25 состояний и результатов, 2 250 обучающих и 7 500 тестовых предъявлений, 750 и 1 500 уникальных кадров. Изоляция от зарегистрированных development- и технических данных подтверждена. Внутри серии общие тестовые кадры и вложенные префиксы, n=5 на объём. Во всех трёхклассовых задачах Accuracy выше 33,33%.

На 40 кадрах Accuracy 62,47 ± 7,97% и Macro F1 61,10 ± 9,02%, на 50 кадрах 65,00 ± 6,79% и 63,87 ± 6,75%. Парная Δ Macro F1 50−10 +17,14 ± 9,68 п.п. Рабочие ориентиры не выполнены, молчания нет. Падение среднего веса и E/I-активности сочетается с ростом средней классификации на исследованной сетке. Итоги ограничены трёхклассовым дизайном, разбросом полноты и пятью сериями. PID 10636, шесть процессов, 2 550,54 с.

Доклад в ячейке 12 с нуля, 24 ячейки всего. Все таблицы и рисунки сохранены. Пассивное воспроизведение через `results/svhn-hog-clean-5x5-v1/reproduce.py` в отдельный каталог. Чистое исследование SVHN завершено. Дальнейшие исследования требуют отдельного решения пользователя.

## SVHN · объём обучения HOG-SNN · анализ завершён 17.12.2026

[Научный анализ](svhn-hog-training-size-v1/analysis.md) · [Числа](svhn-hog-training-size-v1/analysis.json) · [Манифест](svhn-hog-training-size-v1/manifest.json) · [Доклад](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_HOG_Training_Size.ipynb#size-talk)

Три исторических B40 и три новые B200, 1 800 новых обучающих предъявлений и 900 предсказаний на 2 700 различных кадрах. Проверены состояния, RNG, веса, квитанции и совпадение первых 120 обучающих предъявлений. Резерв 4 500 кадров закрыт. Серия завершена за 934,29 с с тремя процессами, PID 28448.

Accuracy B40 → B200 66,00 ± 11,92 → 55,11 ± 3,66%. Macro F1 65,90 ± 11,93 → 51,48 ± 4,00%, парная Δ −14,43 ± 8,47 п.п. Доля молчания 0 → 35,89%. При улучшении диагностического Macro F1 прямого входа (73,71 → 80,03%) ослабли веса и упала абсолютная спайковая активность. B40 предпочтительнее как исследовательская база. Рабочие ориентиры не выполнены. Заключительная запланированная проверка закончена.

Доклад в ячейке 7 с нуля, 16 ячеек всего. Графики сохранены без выполнения ядра. Пассивное воспроизведение через `results/svhn-hog-training-size-v1/reproduce.py` в отдельный каталог. Окончательный выбор B и результаты подтверждающей серии приведены выше.

## SVHN · пластичность HOG-SNN · анализ завершён 17.12.2026

[Научный анализ](svhn-hog-plasticity-v1/analysis.md) · [Численные данные](svhn-hog-plasticity-v1/analysis.json) · [Манифест](svhn-hog-plasticity-v1/manifest.json) · [Доклад](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_HOG_Plasticity.ipynb#plast-talk)

Девять новых сетей D/E/F и три исторических B. 1 080 новых обучающих предъявлений и 2 700 предсказаний на 1 260 кадрах. Средняя Accuracy B/D/E/F 66,00 / 67,56 / 58,33 / 63,44%. Macro F1 65,90 ± 11,93 / 66,48 ± 12,08 / 57,31 ± 16,40 / 62,40 ± 11,04%. D−B +0,58 ± 6,20 п.п., E−B −8,59 ± 6,67, F−B −3,51 ± 2,66, взаимодействие +4,51 ± 9,85. Ни один вариант не выполнил рабочие ориентиры. PID 17132, девять процессов, 832,08 с. Подтверждающий резерв закрыт.

Приоритет — завершить исследование. Заключительная проверка объёма обучения завершена. Итог и ограничения приведены выше. Основной блокнот содержит 22 ячейки, доклад начинается в ячейке 12 с нуля. Пассивное воспроизведение через `results/svhn-hog-plasticity-v1/reproduce.py` с выводом в новый каталог.

## SVHN · HOG-SNN v1 · анализ завершён 17.12.2026

[Научный анализ](svhn-hog-adapted-v1/analysis.md) · [Численные данные](svhn-hog-adapted-v1/analysis.json) · [Протокол](svhn-hog-adapted-v1/protocol.md) · [Доклад](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_HOG_Adapted.ipynb#hog-talk)

Девять сетей, три блока, 1 080 обучающих предъявлений и 2 700 предсказаний на 1 260 кадрах train. Macro F1 составила 30,36 ± 3,26% у A (RGB L1), 65,90 ± 11,93% у B (HOG 8×8 L1) и 60,37 ± 9,17% у C (HOG с нормализацией S1). Парные Δ B−A +35,54 ± 14,42 п.п., C−B −5,53 ± 2,99 п.п., C−A +30,01 ± 11,88 п.п. B достиг 66,00 ± 11,92% Accuracy. Нормализация достигла суммы 8,1 во всех 10 800 операциях, но доля целевых спайков снизилась относительно B. На тех же валидационных кадрах центроид HOG дал 82,38 ± 4,53% Macro F1. Прямой вход B дал 73,71%, что указывает на потери в весовом представлении и в спайковом ответе. Сравнение описательное. Технический пилот и CV декодеров исключены из основных метрик.

Координатор PID 24624 завершился за 782,95 с с 9 процессами. Проверены квитанции, хеши, неизменность весов, одинаковые состояния и RNG B/C. Резерв 4 500 кадров закрыт. В блокноте 33 ячейки, доклад начинается в ячейке 19 с нуля. Факторный второй этап пластичности завершён, его итоги приведены выше. Основной анализатор `src/analyze_svhn_hog.py` и первичные файлы сохранены.

## SVHN · линейная диагностика признаков · завершена 17.12.2026

[Анализ](svhn-feature-diagnostics-v1/analysis.md) · [Регистрация](svhn-feature-diagnostics-v1/manifest.json) · [Блокнот](../notebooks/SVHN_Feature_Representation_Diagnostics.ipynb)

Семь представлений, три вложенных объёма и три блока SVHN train. По Macro F1 после L1 лидирует HOG 4×4, 87,71 ± 2,25% при 200 кадрах на цифру. Компактный HOG 8×8 при том же объёме даёт 84,51 ± 2,47% при 324 входах против 1 764. Первый кандидат для короткого пилота — HOG 8×8, второй — HOG 4×4. Показатели получены логистической регрессией. Подтверждающий резерв 4 500 кадров закрыт для подбора. Подготовка первого опыта HOG-SNN описана выше. HOG воспроизводится через scikit-image 0.26.0 в отдельном каталоге зависимостей.

## SVHN RGB · локальный контраст · анализ завершён

[Протокол и команды](svhn-rgb-contrast-v1/protocol.md) · [Манифест](svhn-rgb-contrast-v1/manifest.json) · [Блокнот](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_RGB_Contrast.ipynb)

[Итоговый анализ](svhn-rgb-contrast-v1/analysis.md) · [Сводка JSON](svhn-rgb-contrast-v1/analysis.json) · [Доклад](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_RGB_Contrast.ipynb#contrast-talk)

Проверены 6/6 сетей, 720 обучающих предъявлений и 1 800 предсказаний на 1 260 различных кадрах train. PID 10232, 6 процессов, 670,66 с. Macro F1 30,86 ± 2,23 → 32,91 ± 3,12% (Δ +2,05 ± 2,03 п.п.). Accuracy 32,00 ± 1,76 → 33,89 ± 2,01% (Δ +1,89 ± 1,50 п.п.). Доля самого частого ответа 49,22 → 42,00%, доля спайков цели 33,39 → 33,31%. Эффективная классификация не достигнута. Линейная диагностика дала больший прирост на тех же блоках и служит проверкой признаков. Учёт пилота в научных показателях исключён.

## SVHN RGB · индивидуальная нормализация · анализ завершён 16.12.2026

[Протокол и команды](svhn-rgb-normalized-v1/protocol.md) · [Манифест](svhn-rgb-normalized-v1/manifest.json) · [Блокнот](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_RGB_Normalized.ipynb) · [Диагностика RGB](svhn-rgb-v1/diagnostics.md)

| ID | Назначение | Состояние после анализа |
|---|---|---|
| RGB v1 · диагностика | [Блокнот](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_RGB_Diagnostics.ipynb) · 9 имеющихся сетей | Принято, без новых обучений SNN |
| svhn-rgb-normalized-v1-pilot | [Проверка 3 + 3](../technical/svhn-rgb-normalized-v1/checks.json), seed 42547 | Пара восстановлена, непрерывный технический повтор нормализации совпал. Исключено из науки |
| svhn-rgb-normalized-v1 | 1/5/6, 0/2/3, 9/8/7 · seed 12547, 22547, 32547 | 6/6, 720 + 1 800 предъявлений проверены |

SHA-256 манифеста `d048fa8c134a6595367d94d54495c1aae3aac323d175271612122d2a5c1b4d07`. Путь первичных данных `checkpoints/svhn-rgb-normalized-v1/`.

[Научный анализ](svhn-rgb-normalized-v1/analysis.md) · [Сводка JSON](svhn-rgb-normalized-v1/analysis.json) · [Доклад](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_RGB_Normalized.ipynb#norm-talk)

PID 21764, 6 процессов, время 639,43 с. Проверено 6/6 снимков и результатов, 1 260 различных кадров train, шесть событий verified_on_disk. Блокнот содержит 39 ячеек. Доклад в ячейках 28–38 с нуля, якорь `norm-talk`. Для просмотра ядро не нужно. Пассивный анализатор `src/analyze_svhn_normalized.py`, первичные комплекты в `checkpoints/svhn-rgb-normalized-v1/`. Не повторять обучение или валидацию.

## SVHN RGB · 16.12.2026

| ID | Назначение | Статус |
|---|---|---|
| svhn-rgb-pilot-v1 | [Одна техническая сеть](svhn-rgb-v1/pilot.md), 9 + 9, seed 12065, 9 / 1 / 4 | [Прямой опыт и восстановление](../technical/svhn-rgb-v1/pilot-check.json) совпали. В научные оценки не входит. |
| svhn-rgb-bench-v1 | [9 задач по 3 + 3](../technical/svhn-rgb-v1/bench.json) | [1 и 9 процессов](../technical/svhn-rgb-v1/comparison.json), 3,64×, совпадение 9/9. Технические данные. |
| svhn-rgb-validation-v1 | [Протокол](svhn-rgb-v1/protocol.md), [манифест](svhn-rgb-v1/validation-manifest.json) | [Итог 9/9](svhn-rgb-v1/validation.md). 1 080 обучающих, 2 700 валидационных предъявлений, только SVHN train. Лидер по средней Macro F1 — α₁ (27,43%). |

SHA-256 валидационного манифеста `28b541ed4463c2127974362c506917441032f61dcdfa2abf78abdf5b0b71d855`. [Блокнот](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_RGB_Adapted.ipynb#rgb-home) из 23 ячеек, 6 рисунков, SHA-256 первой редакции `2f316f63c55a77d53b993a34d773ad83f8941c7472c5b5daa3e33ccf9656fc5c`. [Распределения входов](../technical/svhn-rgb-v1/inputs.json).

[Первичные данные](../checkpoints/svhn-rgb-validation-v1/), [события](../checkpoints/svhn-rgb-validation-v1/events.jsonl) и [статус](../checkpoints/svhn-rgb-validation-v1/status.json). PID 15036, 9 процессов, 909,3868 с. Подтверждены 9/9 verified_on_disk. Все 27 отпечатков весов сверены. Три независимых блока, три сопоставляемые сети на блок. Пропущенных задач и ошибок координатора нет.

**Итоговая редакция** из 44 ячеек, SHA-256 `15ac84749853bbc475888027a8bd46a4352287623347c813e9507575a0b7bc7b`. Исходный код первых 23 ячеек сохранён. Обновлены статусы и аналитический вывод ячейки 21. [Детализация](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_RGB_Adapted.ipynb#rgb-results) в ячейках 23–34, [доклад](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN_RGB_Adapted.ipynb#rgb-talk) в 35–43. Всего 19 HTML-таблиц, 16 графических выводов и 10 встроенных копий рисунков для показа.

**Срез на 16.12.2026** · [Сводка](research-summary.md) · [Аудит](technical-audit-2026-12-12.md) · [План](research-roadmap.md)

Нумерация ячеек с нуля. Ключи в таблицах связывают опыты с первичными записями. Где отдельной метки запуска нет, идентификатором служат блокнот, ячейка и параметры записи. Сохранённые копии списков, дозапуски и повторная публикация графиков не увеличивают число опытов.

## SVHN · STDP+All-LTD без добавленного шума · 15–16.12.2026

[Протокол регистрации](svhn-antonov-clean-protocol.md) · [Характеристики входов](../technical/svhn/pilot01/data.json) · [Итоговый анализ](svhn-antonov-clean-analysis.md) · [Результаты в блокноте](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN.ipynb#svhn-final) · [Сценарий доклада](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN.ipynb#svhn-talk)

| Идентификатор | Статус и объём | Источники |
|---|---|---|
| `svhn-pilot01` | Выполнен технический пилот, исключён из научной статистики. [9, 1, 4], seed 12065, 9 train и 9 test. 3/9 верно, во всех случаях предсказана 1. Повтор и восстановление относятся к той же инициализации | [План](../technical/svhn/pilot01/plan.json), [результат](../technical/svhn/pilot01/direct.json), [сверка](../technical/svhn/pilot01/verification.json), [отчёт](svhn-antonov-clean-pilot.md) |
| `svhn-antonov-clean-5x5-v1` | Завершено 25 обучений и 25 тестов. По 10, 20, 30, 40 и 50 обучающих изображений и по 100 тестовых на цифру. 2 250 и 7 500 предъявлений соответственно. Верно 2 484/7 500 (33,12%) | [Манифест](svhn-antonov-clean-manifest.json), [первичные записи](../checkpoints/svhn-antonov-clean-5x5-v1/), [сводка](svhn-antonov-clean-analysis.md) |
| `svhn-benchmark01` | Техническая проверка. 12 одних и тех же задач на 1 и 12 процессах. 88,06 и 20,65 с, 4,26×. Отдельная проверка возобновления и отклонения повреждений. Исключено из научных оценок | [План](../technical/svhn/benchmark01/plan.json), [замеры](../technical/svhn/benchmark01/comparison.json), [проверки](../technical/svhn/benchmark01/checks.json), [отчёт](svhn-antonov-clean-execution.md) |

SHA-256 файла научного манифеста `8a4558bb77fea727be7b753bd0465a75db1cd887ef5ecf59b417293ccefdc54c`. Поле `execution_authorized=false` сохраняет статус регистрации. Разрешение дано отдельно по хешу файла. Поле `plan_sha256` в [контексте исполнения](../checkpoints/svhn-antonov-clean-5x5-v1/context.json) содержит внутреннюю контрольную сумму записи плана. SHA-256 плана пилота `d20364f52cc9d71a13ef25cc0403a2c57a5d3f42aa5a29f5732dbff77f703988`.

### Две сессии координатора, одна научная серия

| PID и идентификатор сессии | События [журнала](../checkpoints/svhn-antonov-clean-5x5-v1/events.jsonl) | Включено |
|---|---|---:|
| 25228 · `f31216a71b88456eac3b805dd2aedb84` | 12 назначений, 12 ошибок `BrokenProcessPool`, нет `verified_on_disk`. Файл `coordinator.pid` сохранил этот PID | 0 |
| 908 · `e83a85f550c14cd6985e033d3ea1f0c9` | Полная очередь из 25 задач, пустые `skipped` и `resume_test`. По 25 событий `submitted` и `verified_on_disk`, завершение `complete` | 25 |

[Итоговый статус](../checkpoints/svhn-antonov-clean-5x5-v1/status.json) и [телеметрия](../checkpoints/svhn-antonov-clean-5x5-v1/resources-e83a85f550c14cd6985e033d3ea1f0c9.json) относятся к PID 908. На 12 процессах прошло 2 702,6255 с (45 мин 02 с по целым секундам). Аварийный запуск в этот интервал не входит.

Каталог опыта имеет вид `svhn-clean-s{s}-n{n}`, где s — серия 1–5, n — объём обучения на класс. Например, для [s = 1, n = 10](../checkpoints/svhn-antonov-clean-5x5-v1/svhn-clean-s1-n10/) каталог `train/` содержит `post_training.brian2`, `weights.npz` и `result.json`. В [test/result.json](../checkpoints/svhn-antonov-clean-5x5-v1/svhn-clean-s1-n10/test/result.json) сохранены индивидуальные ответы и счётчики спайков. У каждой фазы есть `receipt.json`. [Пассивный анализатор](../src/analyze_svhn_clean.py) сверяет комплекты и сопоставляет с `FINAL_RESULTS` ячейки 18 архива по серии, объёму, порядку цифр и seed. Технические запуски исключены.

**Редакции блокнота SVHN.** SHA-256 версии из 48 ячеек до добавления научных итогов `638294bd0dce69d3e6dfa4033a08defdd0c3ab42db50855bf6091f62cd2f9470`. Входы показаны в ячейках 4, 7 и 11, выборки в 16, код в 19, пилот в 23, 25, 28 и 31. [Техническое приложение](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN.ipynb#svhn-runner) занимает ячейки 38–47. Сведения о 25 ожидающих задачах в [dry-run](../technical/svhn/benchmark01/dry-run.json) относятся к подготовке. [Научная часть](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN.ipynb#svhn-final) начинается с ячейки 48. Отдельные 10-классовые опыты SVHN с суррогатными градиентами остаются в архиве Colab.

**Итоговая версия от 16.12.2026.** SHA-256 блокнота из 102 ячеек `30ae54d4fcd4bfb7c79bc711083d04980d7fb2844f3bb24000730c3a96a148fc`. Исходные 48 ячеек вместе с выводами совпадают с версией до дополнения. Аналитика и выводы занимают ячейки 48–89 (11 таблиц, 18 рисунков, включая 25 матриц). [Доклад для научного руководителя](../notebooks/Antonov_Model_STDP-ALL_LTD_SVHN.ipynb#svhn-talk) в ячейках 90–101 содержит 14 встроенных иллюстраций из аналитического раздела. Просмотр без запуска ядра.

## Архив Colab

Источник всех строк раздела — [notebooks/SVHN_SNN_Noise_Surrogate + Antonov_Model_STDP-ALL_LTD_MNIST_IMPORTED_FROM_GOOGLE_COLLAB.ipynb](../notebooks/SVHN_SNN_Noise_Surrogate%20%2B%20Antonov_Model_STDP-ALL_LTD_MNIST_IMPORTED_FROM_GOOGLE_COLLAB.ipynb), 43 ячейки. Для старых опытов в проекте сохранены программы, выводы и часть числовых списков. Обученных файлов этих сетей в `checkpoints/` нет.

| Ячейки | Первичный ключ | Что выполнено | Где смотреть |
|---|---|---|---|
| 0 | `S43TPpBzK9-V` | SVHN, IF, одно обучение, чистая Accuracy 85,47% | [SVHN](svhn-surrogate-analysis.md) |
| 1 | `6SaRKY3_Kti2` | SVHN, LIF, одно обучение, 86,25% | [SVHN](svhn-surrogate-analysis.md) |
| 2 | `QuwHCK1dDZUw` | SVHN, ALIF в архиве, Synaptic в коде, одно обучение, 80,16% | [SVHN](svhn-surrogate-analysis.md) |
| 3 | `xYr3skgl5cp4` | SVHN, SLIF в архиве, RLeaky в коде, одно обучение, 83,13% | [SVHN](svhn-surrogate-analysis.md) |
| 4 | `8jVlauI6UHmu` | Проект локального обучения SVHN. Вывод пуст, завершение не подтверждено | [Границы данных](svhn-surrogate-analysis.md) |
| 5 | `mnist3`, seed 42 | Ранняя проверка STDP и STDP+All-LTD на [0, 1, 2], 33,33 и 66,67% | [Пилоты](mnist-antonov-clean-analysis.md) |
| 6 | `mnist3` v4, seed 42 | Два локальных правила, 36,67 и 83,33% | [Пилоты](mnist-antonov-clean-analysis.md) |
| 7 | `mnist3` v5, seed 42 и 123 | Два локальных правила, средние 36,67 и 76,67% | [Пилоты](mnist-antonov-clean-analysis.md) |
| 8 | `OriginalAntonovModel`, seed 12156 | Чистый пилот [0, 1, 4], 30 train и 30 test, 28 верно | [Пилоты](mnist-antonov-clean-analysis.md) |
| 9–19 | `FINAL_RESULTS` в 18 | Основной чистый MNIST, 25 пар (серия, n), среднее 78,59% | [25 записей](mnist-antonov-clean-analysis.md) |
| 20–41 | `SAVED_CONTROL_RESULTS` в 41 | Контрольный чистый MNIST, 25 пар (серия, n), среднее 76,79%. Ячейки 28, 33 и 37 промежуточные | [25 записей](mnist-antonov-clean-analysis.md) |
| 42 | `calculate_statistics` | Сводка и графики двух списков, без нового обучения | [Интерпретация](mnist-antonov-clean-analysis.md) |

В ячейках 0–3 сохранены и чистые, и шумовые оценки последней эпохи. Шумовые ряды ранних Brian2-пилотов 5–7 также сохранены в анализе MNIST. Обе серии по 25 относятся к STDP+All-LTD без дополнительного шума. Результаты ранних пилотов не входят ни в эти 50, ни в локальную основную серию.

## Локальный технический пилот

[Блокнот PILOT](../notebooks/Antonov_Model_STDP-ALL_LTD_MNIST_Noise_PILOT.ipynb), 24 ячейки. Метка `antonov-noise-pilot`, `run_id=1` в собственной конфигурации. Настройки в 5, состояние и проверки в 14–16, выводы в 18–19 и 23. [Первичный отчёт](../checkpoints/antonov-noise-pilot/pilot-audit.json) содержит также диагностические повторы чистого теста и специальную проверку очереди.

- Путь `checkpoints/antonov-noise-pilot/trained-27976e453e36f870/` содержит [состояние](../checkpoints/antonov-noise-pilot/trained-27976e453e36f870/state.brian2), [метаданные](../checkpoints/antonov-noise-pilot/trained-27976e453e36f870/metadata.json) и [конфигурацию](../checkpoints/antonov-noise-pilot/trained-27976e453e36f870/evaluations/config-ab0e2d3ca533ec94.json). SHA-256 файла состояния `efb33a44e70e48860048469e2529fa00b727a272249a48d656e4c34e1ecad318`.
- Параметры `control`, `random`, `classes=None`, `base_seed=2026`, [7, 2, 3], 3 train и 3 test на класс, одна сеть, `svhn_centered`, один шумовой повтор. На обучение ушло 9,087 с. Сравнение весов выявило 11 190 изменений S1. Сохранены 4 500 мс и 45 000 шагов сети.
- Два чистых повтора проверки дали одинаковые спайковые счётчики. Подтверждена доставка отложенного события `synapses_3_pre` после восстановления и совпадение состояния. Обе проверки на девяти изображениях и специальный тест очереди исключены из числа научных условий.

| Условие | ID с переходом к JSON | Верно | Accuracy, % | Ничьи, % | Молчание, % | Тест, с |
|---|---|---:|---:|---:|---:|---:|
| Контроль | [5f9fcece159c9ecd](../checkpoints/antonov-noise-pilot/trained-27976e453e36f870/evaluations/config-ab0e2d3ca533ec94/clean-sigma0-r0000-5f9fcece159c9ecd.json) | 6/9 | 66,67 | 0 | 0 | 8,995 |
| Гауссовский 0,30 | [2b6b27701b13634e](../checkpoints/antonov-noise-pilot/trained-27976e453e36f870/evaluations/config-ab0e2d3ca533ec94/gaussian-sigma0.3-r0001-2b6b27701b13634e.json) | 2/9 | 22,22 | 33,33 | 0 | 9,347 |
| Мультипликативный 0,30 | [1ce063e43c7328f3](../checkpoints/antonov-noise-pilot/trained-27976e453e36f870/evaluations/config-ab0e2d3ca533ec94/multiplicative-sigma0.3-r0001-1ce063e43c7328f3.json) | 5/9 | 55,56 | 0 | 0 | 9,201 |

## Локальная научная серия · опыт № 1

[Блокнот MNIST Noise](../notebooks/Antonov_Model_STDP-ALL_LTD_MNIST_Noise.ipynb), исходные ячейки 0–22. `antonov-noise-main`, `run_id=1`, [7, 2, 3], 120 train и 300 test. Серия завершена 06.12.2026. Ячейки 5, 8, 10, 12, 15–16, 18, 20–22. [Научный анализ](mnist-antonov-noise-analysis.md) содержит индивидуальные ссылки, все матрицы и времена. Ключ строки состоит из конфигурации и тройки `(noise_type, sigma, noise_repeat)`.

| Артефакт | Назначение |
|---|---|
| [trained-8c756fd744c4b603](../checkpoints/antonov-noise-main/trained-8c756fd744c4b603/metadata.json) · [state.brian2](../checkpoints/antonov-noise-main/trained-8c756fd744c4b603/state.brian2) | Единственное научное обучение, подпись, индексы train, SHA-256 состояния, динамики, весов, RNG |
| [config-e17e733a7f539a1e](../checkpoints/antonov-noise-main/trained-8c756fd744c4b603/evaluations/config-e17e733a7f539a1e.json) | Тестовые индексы, порядок классов, все семь базовых потоков, привязка к обучению |
| [plan-646e1a35fd7ad707](../checkpoints/antonov-noise-main/trained-8c756fd744c4b603/evaluations/plan-646e1a35fd7ad707.json) | Одна сеть, три поля шума, сетка σ, ссылка на конфигурацию |
| [25 JSON](../checkpoints/antonov-noise-main/trained-8c756fd744c4b603/evaluations/config-e17e733a7f539a1e/) | Один контроль 91,00%, 24 шумовых прохода, при 0,30 средние 89,22 и 89,33% |
| [run-status.json](../checkpoints/antonov-noise-main/run-status.json) · [handoff-status.json](../checkpoints/antonov-noise-main/handoff-status.json) | Итог и передача процесса. Два уже готовых прохода и 23 вычисленных при продолжении |
| [Каталог журналов](../checkpoints/antonov-noise-main/) | `run.stdout.log`, `run.stderr.log`, `continuation.stdout.log`, `continuation.stderr.log`. Файл `.series.lock` служит для блокировки |
| [src/resume_antonov_noise_main.py](../src/resume_antonov_noise_main.py) | Исполняет код до ячейки запуска. Для пассивного чтения JSON запускать нельзя |

## Завершённое расширение MNIST · 13.12.2026

Серия `mnist-antonov-noise-5net-20261213-v1`, протокол `expanded_control_fixed40`. [Регистрация](mnist-antonov-noise-expanded-protocol.md) · [Манифест](mnist-antonov-noise-expanded-manifest.json) · [Итог](mnist-antonov-noise-expanded-analysis.md) · [SHA-256 и события](mnist-antonov-noise-expanded/audit.json).

| № | Группы | Чистая Accuracy | Первичные файлы | Проходы |
|---:|---|---:|---|---:|
| 1 | [7, 2, 3] | 91% | [Ссылка на уже учтённый опыт](../checkpoints/antonov-noise-main/) | 25 |
| 2 | [2, 1, 0] | 64% | [Состояние и метаданные](../checkpoints/mnist-antonov-noise-5net-20261213-v1-run-02/checkpoint/metadata.json) · [Условия](../checkpoints/mnist-antonov-noise-5net-20261213-v1-run-02/) | 25 |
| 3 | [5, 9, 3] | 68% | [Состояние и метаданные](../checkpoints/mnist-antonov-noise-5net-20261213-v1-run-03/checkpoint/metadata.json) · [Условия](../checkpoints/mnist-antonov-noise-5net-20261213-v1-run-03/) | 25 |
| 4 | [8, 1, 0] | 68% | [Состояние и метаданные](../checkpoints/mnist-antonov-noise-5net-20261213-v1-run-04/checkpoint/metadata.json) · [Условия](../checkpoints/mnist-antonov-noise-5net-20261213-v1-run-04/) | 25 |
| 5 | [2, 1, 3] | 56% | [Состояние и метаданные](../checkpoints/mnist-antonov-noise-5net-20261213-v1-run-05/checkpoint/metadata.json) · [Условия](../checkpoints/mnist-antonov-noise-5net-20261213-v1-run-05/) | 25 |

Пять обученных сетей, 125 уникальных ключей, 37 500 тестовых предъявлений. Опыт № 1 не прибавлять к этим пяти повторно. Только № 2–5 имеют 100 файлов индивидуальных ответов с 30 000 строками. [Статус](../checkpoints/mnist-antonov-noise-5net-20261213-v1/status.json) и [журнал](../checkpoints/mnist-antonov-noise-5net-20261213-v1/events-55379c6e35b24e76926bec50dbeb656e.jsonl) относятся к продолжению с 12 процессами. Время 6 980,51 с. Статус complete. [Эквивалентность](mnist-antonov-noise-equivalence.md) и [бенчмарк](mnist-antonov-noise-benchmark.md) — отдельные технические проверки, исключённые из научных оценок.

### Аналитический раздел блокнота · 14.12.2026

[Основной блокнот](../notebooks/Antonov_Model_STDP-ALL_LTD_MNIST_Noise.ipynb) содержит 121 ячейку. Исходные ячейки 0–22 с выводами опыта № 1 сохранены. В ячейках 23–55 размещены итоги пяти сетей, 45 таблиц и 3 рисунка. При подготовке аналитики 18 ячеек кода выполнены в отдельном ядре. Для воспроизведения аналитики начните с ячейки 24 в чистом ядре `.venv313` из корня проекта или папки `notebooks`. Вывод [пассивного анализатора](../src/analyze_antonov_noise.py) совпал с [опубликованной сводкой](mnist-antonov-noise-expanded/statistics.json).

### Программная реализация расширенного эксперимента · 14.12.2026

Ячейки 56–72 дополняют тот же блокнот. Все 17 новых ячеек имеют тип Markdown. В них приведены 38 фрагментов семи файлов со ссылками на функции и строки. Ячейки 0–55, включая все прежние выводы, сохранены без изменений.

| Ячейки | Содержание |
|---|---|
| 56–59 | Манифест, порядок классов, seed, выборки и создание сети |
| 60–63 | STDP+All-LTD, снимок после обучения, восстановление динамики и RNG |
| 64–66 | Общие поля шума, полный проход, голосование и примеры из первичных JSON |
| 67–69 | Пул процессов, очередь зависимых задач и фактические времена выдачи |
| 70–72 | Предсказания, запись и восстановление комплектов, команда запуска |

[Журнал](../checkpoints/mnist-antonov-noise-5net-20261213-v1/events-55379c6e35b24e76926bec50dbeb656e.jsonl) подтверждает идентификатор серии, PID 14048 и 12 рабочих процессов. В ячейке 72 приведена эквивалентная команда по аргументам [точки входа](../src/run_antonov_noise_expanded.py) и записи о старте. Дословная строка PowerShell в журнале отсутствует.

**Источники фрагментов.** Приведены SHA-256 файлов на дату оформления раздела. В последнем столбце отмечено, для каких файлов возможна сверка с полем `runtime.modules` [сохранённого аудита](mnist-antonov-noise-expanded/audit.json).

| Файл | SHA-256 | Сопоставление с запуском |
|---|---|---|
| [run_antonov_noise_expanded.py](../src/run_antonov_noise_expanded.py) | `8e2cd678fd3ef032af3443dc99daf850e45ca1c46735b7561f9a1fa5396aadeb` | Хеш не записывался в runtime.modules |
| [antonov.py](../src/snn_parallel/antonov.py) | `f9e2fc13eb02094da6d969d9cf8e10fa64c1588a5b4b9bd65ee27a0261ae42ad` | Совпадает |
| [simulation.py](../src/snn_parallel/simulation.py) | `61349810619b2b2bc2fdb90a880f4aeab247ccb4a16933916a7ad378120d50c4` | Совпадает |
| [coordinator.py](../src/snn_parallel/coordinator.py) | `0f1e73d9ace079607bc19a308c4142c0626f65d24893a735dda9a590cf3249cf` | Хеш не записывался в runtime.modules |
| [contracts.py](../src/snn_parallel/contracts.py) | `b7159097b2c8da8a2f36c44d83049c3d5533f2c9dd5b96247dcdb17b3ca6fcef` | Совпадает |
| [storage.py](../src/snn_parallel/storage.py) | `cc87cb97bb4e4cbb6d66420b964e3e6495695a0f950250b20132ed2c5c042336` | Хеш не записывался в runtime.modules |
| [resources.py](../src/snn_parallel/resources.py) | `43f9c26aa3763fe5ebcff27eecad5ba61e95559647fc0a17bfe689686e252aec` | Совпадает |

### Единая визуализация пяти экспериментов · 14.12.2026

В [основном блокноте](../notebooks/Antonov_Model_STDP-ALL_LTD_MNIST_Noise.ipynb) сохранены 44 новых рисунка. Раздел 73–106 самостоятелен. Для просмотра ядро не требуется. Для отрисовки достаточно ячеек кода с 74 по 105 в чистом ядре `.venv313`. Индексы ячеек отсчитываются от нуля.

- Ячейки 74–77 читают манифест, [вывод пассивного анализатора](../src/analyze_antonov_noise.py) по 125 проходам, 100 файлов индивидуальных ответов и [готовые измерения](../technical/benchmark/bm01/summary.json). Встроенный снимок из присланного примера в блокнот не перенесён.
- В ячейках 78–93 размещены девять сводных рисунков. **Изменение Accuracy = шум − контроль**. Для сравнения со снижением из ячеек 23–55 знак нужно обратить.
- Ячейки 94–105 содержат единый шаблон и по семь рисунков для каждой сети. В каждой группе показаны входы, точность и её изменение, полнота, диагностика голосования и 25 отдельных матриц. Шкала матриц от 0 до 100, яркость изображений от 0 до 255.

Для каждой цифры взято первое предъявление в порядке `test_indices`. Для сети и повтора PCG64 воссоздаёт полное поле размера (300, 28, 28). Индексы для отображения применяются после преобразования в `svhn_centered`. В ячейке 76 совпали SHA-256 исходных [IDX](../data/MNIST/raw/), пяти выборок, 15 полей шума и всех 125 пар «частоты, метки» с контрольными суммами научных данных. На рисунках показано поле R1 при обоих видах шума и четырёх ненулевых σ. Индивидуальные ответы доступны только у № 2–5.

| Сеть | Ячейка | Порядок цифр | Индексы MNIST test | Seed поля R1 |
|---|---:|---|---|---:|
| 1 | 97 | [7, 2, 3] | [36, 186, 76] | 6264283499328689948 |
| 2 | 99 | [2, 1, 0] | [291, 39, 101] | 14579797226079809555 |
| 3 | 101 | [5, 9, 3] | [53, 235, 51] | 12530089290691071769 |
| 4 | 103 | [8, 1, 0] | [179, 189, 55] | 2286500245056745536 |
| 5 | 105 | [2, 1, 3] | [38, 267, 44] | 491769849531573839 |

### Сценарий для научного руководителя · 15.12.2026

[Сценарий доклада](../notebooks/Antonov_Model_STDP-ALL_LTD_MNIST_Noise.ipynb#snn-talk) занимает ячейки **107–120**. Оглавление находится в ячейке 107. Основной маршрут для встречи — [12. Итоговые научные выводы](../notebooks/Antonov_Model_STDP-ALL_LTD_MNIST_Noise.ipynb#snn-talk-12), ячейка **119**. Здесь отдельно разобраны оба вида шума при всех σ, отклики сетей и цифр, спайковая активность, смена решений и чувствительность к исключению № 1. В конце есть краткое заключение и материалы для вопросов.

| Что показать | Пункты доклада | Ячейки с готовыми рисунками |
|---|---|---|
| Цель, методика, примеры MNIST | 1–3 | 79, 97, 99, 101, 103, 105 |
| Результаты сетей, средние и разброс | 4–5 | 81, 79 |
| Матрицы и полнота цифры 1 | 6–7 | 83, 103, 85 |
| Активность, смена решений и чувствительность | 8–10 | 87, 89, 91 |
| Затраты, выводы и границы обобщения | 11–13 | 93, 79, 89, 81, 85 |

**Точные переходы к рисункам.** Раньше ссылка вела к подписи перед кодом целой ячейки. В одном выводе могло быть до семи разных рисунков. С 15.12.2026 ссылки из доклада открывают отдельные рисунки внутри пункта 12 (ячейка 119). Для этого 17 выбранных PNG из сохранённых выводов помещены во вложения Markdown без перерисовки. Каждый файл побайтово совпадает с соответствующим PNG научного блокнота. Исходные выводы сохранены.

Имя вложения `mnist-103-6.png` и адрес `#snn-view-103-6` указывают на ячейку 103 и шестой рисунок в ней. Номер ячейки отсчитывается от нуля, номер рисунка от единицы. В ячейке 79 отдельные переходы предусмотрены для средней Accuracy и её изменения. В ячейке 103 раздельно адресованы примеры MNIST и матрицы сети № 4 для контроля и двух видов шума. Под каждым изображением есть возврат к началу пункта 12, к указателю и к связанным частям доклада.

Проверка ссылок выполнена в браузере без интерфейса с локальными рендерерами Markdown и вложений VS Code и его обработчиком переходов. При двух размерах окна и в двух режимах доверия разрешились 208 ссылок, включая 58 переходов к изображениям. Для каждого такого перехода проверены адрес, видимость начала изображения и соответствие PNG. Полный интерфейс редактора не запускался. Если целевая ячейка ещё не отрисована, используйте «Структура» или Ctrl+F по заголовку «12. Итоговые научные выводы».

SHA-256 редакции до уточнения ссылок и расширения пункта 12 — `ef0faa71aa15e37bc9c302e7208ff5bd3ce10c1cedf11be52d19c11e567d28e0`. Научные данные не пересчитывались.

В рабочем файле до оформления доклада оказалось **106 ячеек**. Последняя Markdown-ячейка № 106 «Что показать научному руководителю» восстановлена по предыдущей редакции. После приведения текстовых представлений PNG к прежней форме восстановленный блокнот из 107 ячеек точно совпал по SHA-256 с зарегистрированной версией. В ячейках 0–106 добавлена только навигация в Markdown. Все 49 ячеек кода и 118 выводов сохранены.

### Сверка SHA-256 блокнота

До переноса визуализации локальная версия из 73 ячеек уже отличалась от зарегистрированной ранее редакции из 73 ячеек. Отличия связаны с сериализацией JSON, порядком ключей, представлением текстовых выводов, окончаниями строк и одним дополнительным переводом строки в Markdown-ячейке 17. Первые 73 ячейки приложенного варианта совпали с локальными. Существующие 73 ячейки и все 71 сохранённый вывод оставлены без правок.

Код ниже сверяет текущую редакцию из 121 ячейки, рабочий файл до оформления доклада, зарегистрированные 107 ячеек с визуализацией и предшествующие редакции. Все преобразования выполняются в памяти из корня проекта. Контрольные суммы и байтовые смещения действительны до пересохранения файла редактором.

Манифест фиксирует исходный файл из 23 ячеек. Проверка `verify_sources` координатора по-прежнему отклонит дополненный блокнот при `--dry-run` и `--execute`. Пассивный анализатор работает с первичными JSON.

```python
import json
from hashlib import sha256
from pathlib import Path

plan = json.loads(Path("results/mnist-antonov-noise-expanded-manifest.json").read_bytes())
source = plan["sources"]["notebook"]
current = Path(source["path"]).read_bytes()
assert sha256(current).hexdigest() == "b10c09a2789a1304a4505bf07d213bce80f6f015144db82fb8cffeab5a8a4713"
full = json.loads(current)
assert len(full["cells"]) == 121
assert all(c["cell_type"] == "markdown" for c in full["cells"][107:])

# Сверяем каждую иллюстрацию пункта 12 с соответствующим сохранённым выводом.
brief = full["cells"][119]
assert len(brief["attachments"]) == 17
for name, data in brief["attachments"].items():
    cell, figure = map(int, name.removeprefix("mnist-").removesuffix(".png").split("-"))
    original_png = full["cells"][cell]["outputs"][figure - 1]["data"]["image/png"]
    assert original_png == data["image/png"]
    assert f'attachment:{name}' in "".join(brief["source"])

def serial(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode()

# Убираем только навигационные строки из копии в памяти.
previous = {**full, "cells": full["cells"][:107]}
figures = (79, 81, 83, 85, 87, 89, 91, 93, 97, 99, 101, 103, 105)
for fig in figures:
    top, bottom = previous["cells"][fig-1], previous["cells"][fig+1]
    s = "".join(top["source"])
    s, marker, _ = s.rpartition(f'\n\n<span id="snn-fig-{fig}">')
    assert marker and top["cell_type"] == "markdown"
    top["source"] = s.splitlines(True)
    back, _, s = "".join(bottom["source"]).partition("\n\n")
    assert back.startswith("↩ [К докладу]") and bottom["cell_type"] == "markdown"
    bottom["source"] = s.splitlines(True)

on_disk = serial({**previous, "cells": previous["cells"][:106]})
assert sha256(on_disk).hexdigest() == "88f3c49312eb70fee1c644dd9d93ea11bd7148c173a1b4aad52023fbf1d43b9a"
for c in previous["cells"][73:]:
    for out in c.get("outputs", []):
        data = out.get("data", {})
        if "text/plain" in data:
            data["text/plain"] = "".join(data["text/plain"])
visual = serial(previous)
assert sha256(visual).hexdigest() == "d6aea2fa91b453e4adcf11ab1be9c273640442f100e835b4de920fca78793c14"
before = visual[:2404141] + visual[8387353:]
assert sha256(before).hexdigest() == "05ecaf015449aa162617a61331a6d22b4c34d14c1f6e6293713b1d001449197b"
doc = json.loads(before)
assert len(doc["cells"]) == 73 and json.loads(current)["cells"][:73] == doc["cells"]

from copy import deepcopy

def ordered(d, keys):
    return {k: d[k] for k in keys.split() if k in d}

def historical(doc, n):
    # Только в копии в памяти возвращаем порядок ключей и строковый вид выводов.
    q = deepcopy({**doc, "cells": doc["cells"][:n]})
    meta = q["metadata"]
    meta["language_info"] = ordered(meta["language_info"], "name version mimetype file_extension pygments_lexer")
    for i, c in enumerate(q["cells"]):
        keys = "execution_count outputs source" if i == 14 else "source execution_count outputs"
        q["cells"][i] = ordered(c, "cell_type id metadata " + keys)
        for j, out in enumerate(c.get("outputs", [])):
            if "text" in out:
                out["text"] = "".join(out["text"])
            if "data" in out:
                order = "text/plain text/html image/png" if i < 23 else "image/png text/html text/plain"
                out["data"] = {k: "".join(v) for k, v in ordered(out["data"], order).items()}
                if "image/png" in out["metadata"]:
                    out["metadata"]["image/png"] = ordered(out["metadata"]["image/png"], "width alt")
            c["outputs"][j] = ordered(out, "output_type name text data metadata")
    # Историческая строка Markdown заканчивалась точкой без дополнительного перевода строки.
    q["cells"][17]["source"][4] = q["cells"][17]["source"][4].removesuffix("\n")
    return (json.dumps(q, ensure_ascii=False, indent=1) + "\n").replace("\n", "\r\n").encode()

assert sha256(historical(doc, 23)).hexdigest() == source["sha256"]
assert sha256(historical(doc, 56)).hexdigest() == "f82e34591782d6d2cd7d43c8d84f77ca1d6be996ee099810fe59003398d0bc0f"
assert sha256(historical(doc, 73)).hexdigest() == "97a9309ba12cb1f8a4437f44d4283812448d93d83fe570d8a7404b247b7a3689"
```

## Общие источники

[Исходные IDX](../data/MNIST/raw/) содержат изображения и метки двух разбиений. [requirements.txt](../requirements.txt) задаёт версии. [Манифест SHA-256](../backups/2026-12-12-before-snn-v4/SHA256-before.txt) перечисляет файлы до оформления v4, включая все первичные артефакты и окружение. [ZIP](../backups/2026-12-12-before-snn-v4/snn-research.zip) содержит только предыдущий навык.

Ранее выполненные проверки локальной среды (Brian2 на CPU и PyTorch/snnTorch на Intel Arc) отражены в [контексте](../.agents/skills/snn-research/references/project-context.md). Они не измеряют качество классификаторов. Для RGB завершена отдельная предварительная валидация.
