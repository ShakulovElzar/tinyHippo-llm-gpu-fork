# Демо: память LLM на модели гиппокампа

## Что делает
1. Запоминаем N фактов. Каждый получает номер (индекс). Текст лежит в таблице.
2. Сон: гиппокамп проигрывает факты, кора (EC LV) учится от него.
3. Отключаем гиппокамп от коры.
4. Спрашиваем факт. Кора отвечает активностью, декодер превращает её в индекс, по индексу берём текст.

Число в таблицах = доля проб, в которых кора ответила этим фактом. Seed 202, WORKLOG §78.

## Сколько фактов держит
| Фактов | Масштаб | Верно | Угадывание (1/N) | Свой факт на 1-м месте |
|---|---|---|---|---|
| 20 | 12%, GPU | 0.12 | 0.05 | почти нет |
| 15 | 12%, GPU | 0.14 | 0.07 | почти нет |
| 10 | 12%, GPU | 0.63 | 0.10 | 6 из 10 (+1 ничья) |
| 6 | 12%, GPU | 0.67 | 0.17 | 6 из 6 |
| 3 | 1%, CPU | 0.72 | 0.33 | 2 из 3 (+1 ничья) |

Держит около 10. Ошибки уходят в соседние факты на входе (слоты стоят рядом на кольце), не в случайные.

## 10 фактов (два лучших ответа коры)
| Спрашиваем факт | Ответ коры | |
|---|---|---|
| m0 Glenn L. Martin Company was founded by Glenn L. Martin. | m1 0.50, m9 0.33 | ✗ |
| m1 Ian Marter died in the city of London. | m1 1.00 | ✓ |
| m2 Katniss Everdeen was created by Suzanne Collins. | m1 0.67, m3 0.17 | ✗ |
| m3 Princess Alice, Duchess of Gloucester is affiliated with the religion of Anglicanism. | m3 0.83, m5 0.17 | ✓ |
| m4 Edward Cullen was performed by Robert Pattinson. | m5 0.67, m4 0.33 | ✗ |
| m5 Macbeth was created by William Shakespeare. | m5 1.00 | ✓ |
| m6 Shawn Bradley plays the position of center. | m6 0.83, m7 0.17 | ✓ |
| m7 The author of Red Storm Rising is Tom Clancy. | m6 0.50, m7 0.50 | ничья |
| m8 Meilen Tu is a citizen of the United States of America. | m8 0.83, m7 0.17 | ✓ |
| m9 The author of Rising is Tom Clancy. | m9 0.83, m8 0.17 | ✓ |

## 6 фактов
| Спрашиваем факт | Ответ коры | |
|---|---|---|
| m0 Glenn L. Martin Company was founded by Glenn L. Martin. | m0 0.67, m5 0.33 | ✓ |
| m1 Ian Marter died in the city of London. | m1 0.67, m2 0.17 | ✓ |
| m2 Katniss Everdeen was created by Suzanne Collins. | m2 0.67, m1 0.17 | ✓ |
| m3 Princess Alice, Duchess of Gloucester is affiliated with the religion of Anglicanism. | m3 0.83, m2 0.17 | ✓ |
| m4 Edward Cullen was performed by Robert Pattinson. | m4 0.67, m5 0.33 | ✓ |
| m5 Macbeth was created by William Shakespeare. | m5 0.50, m0 0.33 | ✓ |

## 3 факта, с вопросами текстом
```
python llm/bench/v2_e2e.py 202
```
Mac, CPU, около 25 мин. Факты и вопросы: [demo_facts.json](demo_facts.json). Вывод:
```
cortex table (rows = cued memory, cols = answer):
 [[0.83 0.17 0.  ]
 [0.5  0.5  0.  ]
 [0.   0.17 0.83]]
'Who founded the Glenn L. Martin Company?' -> [('m0', 0.83), ('m1', 0.17)]
'Where did Ian Marter die?' -> [('m0', 0.5), ('m1', 0.5)]
'Who created Katniss Everdeen?' -> [('m2', 0.83), ('m1', 0.17)]
'Capital of France?' -> []
```

## Почему это память, а не проводка (WORKLOG §74b, §74c)
Эти числа из отдельного теста на 3 фактах (та же схема сна), не из прогонов выше: в прогонах выше
нет сети без обучения. Сравнение: кора училась во сне (M) против той же сети без обучения (N), обе после
отключения гиппокампа.
- 1%: M лучше N на 0.25, 8 из 8 сидов, p 0.008.
- 12% GPU: M лучше N на 0.44 / 0.50 / 0.72 / 0.67, 4 из 4 сидов.
- Контроль «учили не тому факту» (S) хуже M: кора выучила именно то, что показал гиппокамп.

## Ограничения
- Какой факт спрашивают, выбирает поиск по словам (TF-IDF), не модель. Модель отвечает, насколько чисто кора держит
  этот факт. Ответы коры посчитаны во время сна (пробы после отключения гиппокампа), в момент вопроса симуляции нет.
  Вопрос, который не совпадает ни с одним фактом по словам (TF-IDF < 0.6), получает «не помню».
- Ошибки идут по соседям на входном кольце, не по смыслу: m7 путается с m6, а не с почти таким же m9.
- 6 проб на строку (шаг 0.17).
- Все числа LLM-демо: 1 сид. Числа «M против N»: 4–8 сидов.
- Подробности: WORKLOG §74b (сон), §78 (это демо).
