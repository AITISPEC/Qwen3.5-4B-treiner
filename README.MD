# 🧠 Система обучения

## 📁 Структура проекта

```
Qwen3.5-4B-treiner/
├── project/               # Ресурсы для обучения
│   ├── model/             # Базовая модель Qwen3.5-4B
│   ├── dataset/           # Датасет (train.parquet)
│   └── merge/             # Слитые LoRA-адаптеры
├── src/                   # Исходный код обучения
│   ├── config.py          # Загрузка конфига, утилиты
│   ├── config.yaml        # Параметры обучения и пути
│   ├── data.py            # Обработка датасета, разбиение
│   └── train.py           # Класс Trainer (CausalLM, LoRA, 4-bit)
├── tools/                 # Вспомогательные скрипты
│   ├── test_matrix.py     # Бенчмарк матриц (CUDA/Triton)
│   ├── json_to_parquet.py # Конвертация JSON → Parquet
└── cli.py                 # Главное CLI-меню
```

---


### Архитектура обучения (src/)

1. **Загрузка датасета** (`data.py`):
   - Парсит `train.parquet` из `project/dataset/`
   - **Стратифицированное разбиение** по `sub_topic` с автоматическим объединением редких классов в `other`
   - Создаёт промпты вида:
     `"Ты — эксперт по физике. Тема: {topic}. Подтема: {sub_topic}. Пользователь спрашивает: {user_msg}. Дай развёрнутый ответ:"`

2. **Тренировочный пайплайн** (`train.py`):
   - Использует **LoRA** (ранг 4, альфа 8) на модулях: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
   - **4-битное квантование** (NF4) через `BitsAndBytesConfig`
   - **Gradient checkpointing** включён
   - **Optimizer:** AdamW с `betas=(0.9, 0.95), eps=1e-8`
   - **Scheduler:** Cosine decay с warmup (15% от шагов)
   - **Dynamic accumulation** (`accumulation_steps = 20`)
   - **Loss:** CrossEntropyLoss с `ignore_index=-100` (для игнорирования промпта)

3. **Особенности реализации**:
   - **Сохранение чекпоинтов** по проценту от общего числа шагов (10%)
   - **Emergency save** при `SIGINT`/`SIGTERM`
   - **Возможность выбора базовой модели** из слитых в `merge/`

### 📊 Конфигурация (config.yaml)

```yaml
training:
  epochs: 3
  max_len: 768
  batch_size: 1
  accumulation_steps: 20
  learning_rate: 5e-5
  weight_decay: 0.01
  fp32: false
  use_triton: true
  num_workers: 4
  warmup_percent: 0.15
  checkpoint_save_percent: 10
  lora_r: 4
  lora_alpha: 8
  lora_dropout: 0.05
```

### 🛠️ Утилиты (tools/)

- **`test_matrix.py`** — бенчмарк умножения матриц для оценки производительности Tensor Cores, сравнивает PyTorch FP32/FP16 и Triton.
- **`json_to_parquet.py`** — конвертирует JSON-диалоги в Parquet для обучения.
- **`add_identity_to_jsons.py`** — добавляет диалоги о самоидентификации модели в датасет (файл `identity_dialogs.json`).

### 🐍 Зависимости

В `requirements.txt`:
- `transformers`, `peft`, `datasets`, `accelerate`
- `torch` (не указан — предполагается установка вручную через `install.bat`)
- `liger-kernel` (оптимизированные функции)
- `tqdm`, `colorama`, `pynvml`, `psutil`
- `fastapi`, `uvicorn` (для API-сервера, но не используется в текущем коде)

---

## 🖥️ CLI-интерфейс (cli.py)

Главное меню предоставляет 7 пунктов:

1. Создать метаданные (запускает `data.py`)
2. Посмотреть метаданные (выводит статистику из `data.yaml`)
3. Логи и мониторинг (показывает файлы в `logs/`)
4. Информация о системе (вызывает `test_matrix.system_info()`)
5. Тест матриц (бенчмарк)
6. Параметры обучения (выводит текущий конфиг)
7. Запустить обучение (запускает `train.start_train()`)

Интерфейс цветной, с прогресс-баром и обработкой `Ctrl+C`.

---

## 🔄 Конвертация в GGUF (`convert_to_gguf.sh`)

Скрипт для преобразования модели в формат `.gguf` для использования в LM Studio:

- Использует `convert_hf_to_gguf.py` из `llama_tools`
- Поддерживает типы: `f16`, `q8_0`, `q4_k_m`
- Проверяет наличие `config.json`
- Исправляет баг `numpy` с `longdouble` на Windows
- Запускается **с правами администратора** (через `powershell`)

---

## 🚀 Как запустить проект

### 1. Установка окружения

```bash
# Активировать venv (если есть)
.venv\Scripts\activate

# Установить зависимости
pip install -r requirements.txt
```

### 2. Подготовка данных

```bash
python cli.py
# Выбрать пункт 1 → Создать метаданные
# Указать тестовый или полный режим
```

### 3. Обучение

```bash
# В меню выбрать пункт 7 → Запустить обучение
# Выбрать режим (полный/тестовый)
```
