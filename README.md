

# 📘 **Transfer Learning for QQP (Quora Question Pairs)**

### *Homework — ShAD (ШАД), Deep Learning / Transfer Learning Module*

Этот проект посвящён применению **transfer learning** к задаче определения дубликатов вопросов на датасете **QQP (Quora Question Pairs)**.
Мы обучаем и сравниваем несколько предобученных моделей, вычисляем метрики на валидации, а затем реализуем полноценный пайплайн поиска дубликатов через эмбеддинги.

---

## ✨ **1. Цели проекта**

В рамках домашнего задания выполняются следующие задачи:

### **Task 1 — Evaluation**

* Рассчитывается accuracy предобученной модели (например, BERT-base).
* Используется оптимизированный inference:

  * GPU
  * `torch.no_grad()`
  * batching
  * `num_workers > 1`

---

### **Task 2 — Comparison of Pre-Finetuned Models**

Сравнение как минимум **3 предобученных моделей**, включая BERT:

Для каждой модели:

* Accuracy на валидации
* Скорость (samples/sec)
* Размер модели (MB)

Все результаты сведены в таблицу и кратко проанализированы.

---

### **Task 3 — Fine-tuning Custom Model**

* Файнтюнинг собственной модели (например, **DeBERTa-v3-base**).
* Используется `transformers.Trainer` или ручной training loop.
* Достигается качество, **не хуже**, чем у BERT baseline.
* Сохраняются необходимые артефакты:

  * `config.json`
  * `tokenizer_config.json`
  * `tokenizer.json`
  * `special_tokens_map.json`
  * `spm.model`
  * `added_tokens.json`
  * `training_args.bin`

Весы **не публикуются**.

---

### **Task 4 — Full Duplicate Search Pipeline**

Реализован полный пайплайн поиска возможных дубликатов:

1. Модель кодирует каждое предложение в эмбеддинг.
2. Для каждого вопроса обучения вычисляются два набора эмбеддингов (`text1`, `text2`).
3. Для произвольного запроса ищутся Top-5 ближайших вопросов:

   * Косинусное сходство
   * Поиск среди всех эмбеддингов
4. Продемонстрированы ≥5 реальных примеров.

---

## 📂 **Структура репозитория**

```
/
├── notebook.ipynb             # Основной ноутбук с решениями всех задач
├── README.md                  # Этот файл
│
├── config.json                # Конфигурация модели после fine-tuning
├── tokenizer_config.json
├── tokenizer.json
├── spm.model
├── special_tokens_map.json
├── added_tokens.json
└── training_args.bin          # Параметры обучения от HF Trainer
```

> Веса модели (`model.safetensors`, `pytorch_model.bin`, checkpoints)
> **не включены** в репозиторий — так как они слишком большие.

---

## 🧠 **Методология**

* Используются модели HuggingFace Transformers.
* Токенизация: `AutoTokenizer`.
* Модели: BERT, RoBERTa, DeBERTa-v3, DistilBERT (вариативно).
* Валидационная метрика: accuracy.
* Для поиска дубликатов:

  * Модель работает как sentence embedder
  * Косинусное сходство: `torch.nn.functional.cosine_similarity`
  * Эмбеддинги кешируются на диск

---

## 📊 **Результаты**

В ноутбуке представлена таблица сравнения:

* точность,
* скорость работы,
* размер моделей,
* результаты поиска дубликатов.


---

## 🔧 **Запуск**

1. Установить зависимости:

```bash
pip install transformers datasets accelerate torch
```

2. Запустить ноутбук или воспроизвести эксперименты вручную.