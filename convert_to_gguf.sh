#!/usr/bin/env bash

# 1. Проверка прав администратора
if ! net.exe session >/dev/null 2>&1; then
    echo "Запрос прав администратора..."
    SCRIPT_PATH=$(cygpath -w "$0")
    powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Start-Process 'C:\Program Files\Git\usr\bin\mintty.exe' -ArgumentList '-h', 'always', '/bin/bash', '-l', \"'$SCRIPT_PATH'\" -Verb RunAs"
    exit 0
fi

echo -e "\033[32mУспешно запущено с правами Администратора!\033[0m"

# === НАСТРОЙКИ ===
LLAMA_TOOLS_DIR="/d/llama_tools"
LLAMA_QUANTIZE="${LLAMA_TOOLS_DIR}/llama-quantize.exe"
VENV_ACTIVATE="${LLAMA_TOOLS_DIR}/.venv/Scripts/activate"

GRAY='\e[90m'
RED='\e[31m'
GREEN='\e[32m'
YELLOW='\e[33m'
CYAN='\e[36m'
NC='\e[0m'

echo -e "${GRAY}Скрипт запущен, проверяю инструменты...${NC}"

if [ -f "$VENV_ACTIVATE" ]; then
    echo -e "${GRAY}Активация виртуального окружения: $VENV_ACTIVATE${NC}"
    source "$VENV_ACTIVATE"
else
    echo -e "${RED}Ошибка: не найден файл активации $VENV_ACTIVATE${NC}"
    read -p "Нажмите Enter для выхода"
    exit 1
fi

if [ ! -f "$LLAMA_QUANTIZE" ]; then
    echo -e "${RED}Ошибка: llama-quantize.exe не найден по пути $LLAMA_QUANTIZE${NC}"
    read -p "Нажмите Enter для выхода"
    exit 1
fi

# --- Исправление бага numpy с longdouble на Windows ---
echo -e "${GRAY}Проверка numpy (исправление OverflowError)...${NC}"
python -c "import numpy" 2>/dev/null
if [ $? -ne 0 ]; then
    echo -e "${YELLOW}numpy не импортируется. Устанавливаю стабильную версию...${NC}"
    pip install --quiet numpy==2.0.2
elif python -c "import numpy; numpy.longdouble(1.0)" 2>/dev/null; then
    echo -e "${GRAY}numpy работает корректно${NC}"
else
    echo -e "${YELLOW}Обнаружен сбойный numpy. Обновляю до исправленной версии...${NC}"
    pip install --quiet --force-reinstall numpy==2.0.2
fi

# === ВЫБОР ПАПКИ С МОДЕЛЬЮ ===
echo -e "${YELLOW}Выберите папку с моделью (где лежит config.json)${NC}"
echo "Оставьте поле пустым для вызова диалога Windows"

read -p "Введите путь к папке (или Enter для GUI): " MODEL_FOLDER_INPUT

# 1. Находим абсолютный Unix-путь к папке, где физически лежит этот скрипт
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)

if [ -z "$MODEL_FOLDER_INPUT" ]; then
    # 2. Конвертируем Unix-путь в чистый Windows-путь (работает в Git Bash, MSYS2)
    # Если используется WSL, замените 'pwd -W' внутри подстановки на 'wslpath -w'
    if command -v cygpath &>/dev/null; then
        WIN_SCRIPT_DIR=$(cygpath -w "$SCRIPT_DIR")
    else
        WIN_SCRIPT_DIR=$(cd "$SCRIPT_DIR" && pwd -W | sed 's|/|\\|g')
    fi

    # 3. Формируем целевой путь Windows до project\merge
    TARGET_PATH="${WIN_SCRIPT_DIR}\\project\\merge"

    # 4. Вызываем современный диалог выбора папки
    MODEL_FOLDER=$(powershell.exe -NoProfile -Command "
        \$dialog = New-Object -ComObject Shell.Application
        # 16 = BIF_EDITBOX, 64 = BIF_USENEWUI (современный вид)
        \$folder = \$dialog.BrowseForFolder(0, 'Выберите папку с моделью (config.json)', 16 + 64, '$TARGET_PATH')
        if (\$folder) { \$folder.Self.Path } else { '' }
    " 2>/dev/null | tr -d '\r')

    if [ -z "$MODEL_FOLDER" ]; then
        echo -e "${YELLOW}Выбор папки отменён.${NC}"
        read -p "Нажмите Enter для выхода"
        exit 0
    fi
    MODEL_FOLDER=$(echo "$MODEL_FOLDER" | sed 's|\\|/|g' | sed 's|^\([A-Za-z]\):|/\L\1|')
else
    MODEL_FOLDER=$(echo "$MODEL_FOLDER_INPUT" | sed 's|\\|/|g' | sed 's|^\([A-Za-z]\):|/\L\1|')
fi


if [ ! -d "$MODEL_FOLDER" ]; then
    echo -e "${RED}Ошибка: папка '$MODEL_FOLDER' не существует.${NC}"
    read -p "Нажмите Enter для выхода"
    exit 1
fi

echo -e "${CYAN}Выбрана папка: $MODEL_FOLDER${NC}"

if [ ! -f "${MODEL_FOLDER}/config.json" ]; then
    echo -e "${YELLOW}Предупреждение: config.json не найден. Возможно, выбран неверный путь.${NC}"
fi

# === МЕНЮ ВЫБОРА ФОРМАТА ===
echo -e "\n${YELLOW}Выберите целевой формат модели:${NC}"
echo "1. f16    (Максимальное качество, оригинальный вес)"
echo "2. q8_0   (Высокое качество, лёгкое сжатие)"
echo "3. q4_k_m (Оптимальный баланс скорости и веса для LM Studio)"

read -p "Введите номер пункта (1, 2 или 3): " CHOICE

case "$CHOICE" in
    1) QUANT_TYPE="f16";    SUFFIX="f16" ;;
    2) QUANT_TYPE="q8_0";   SUFFIX="Q8_0" ;;
    3) QUANT_TYPE="q4_k_m"; SUFFIX="Q4_K_M" ;;
    *)
        echo -e "${YELLOW}Неверный выбор. По умолчанию выбран q4_k_m.${NC}"
        QUANT_TYPE="q4_k_m"; SUFFIX="Q4_K_M"
        ;;
esac

MODEL_NAME=$(basename "$MODEL_FOLDER")
F16_GGUF="${MODEL_FOLDER}/${MODEL_NAME}-f16.gguf"
FINAL_GGUF="${MODEL_FOLDER}/${MODEL_NAME}-${SUFFIX}.gguf"

# === проверка: не перезаписываем существующие файлы ===
if [ -f "$FINAL_GGUF" ]; then
    echo -e "${YELLOW}Файл $FINAL_GGUF уже существует. Удаляю для пересоздания...${NC}"
    rm -f "$FINAL_GGUF"
fi

SKIP_CONVERSION=false
if [ -f "$F16_GGUF" ] && [ "$QUANT_TYPE" != "f16" ]; then
    echo -e "${CYAN}Найден существующий F16 файл: $F16_GGUF${NC}"
    echo -e "${CYAN}Использую его для квантования, пропускаю конвертацию.${NC}"
    SKIP_CONVERSION=true
fi
# ====================================================

# === ШАГ 1: КОНВЕРТАЦИЯ В F16 ===
if [ "$SKIP_CONVERSION" = false ]; then
    echo -e "\n${GREEN}=== ШАГ 1: Конвертация в базовый GGUF (Float 16) ===${NC}"
    python "$LLAMA_TOOLS_DIR/convert_hf_to_gguf.py" "$MODEL_FOLDER" --outtype f16 --outfile "$F16_GGUF" --model-name "Qwen3.5-4B-ru-physic" --no-mtp
    if [ $? -ne 0 ]; then
        echo -e "${RED}Ошибка во время конвертации в F16!${NC}"
        read -p "Нажмите Enter для выхода"
        exit 1
    fi
else
    echo -e "\n${CYAN}=== ШАГ 1: Пропущен (F16 файл уже существует) ===${NC}"
fi

# === ШАГ 2: КВАНТОВАНИЕ (если не f16) ===
if [ "$QUANT_TYPE" != "f16" ]; then
    echo -e "\n${GREEN}=== ШАГ 2: Квантование модели в $SUFFIX ===${NC}"
    "$LLAMA_QUANTIZE" "$F16_GGUF" "$FINAL_GGUF" "$QUANT_TYPE"
    if [ $? -ne 0 ]; then
        echo -e "${RED}Ошибка во время квантования!${NC}"
        read -p "Нажмите Enter для выхода"
        exit 1
    fi

    if [ -f "$F16_GGUF" ]; then
        echo -e "${GRAY}Удаление временного файла: $F16_GGUF${NC}"
        rm -f "$F16_GGUF"
    fi
fi

echo -e "\n${GREEN}=== УСПЕШНО ЗАВЕРШЕНО ===${NC}"
echo -e "Готовый файл для LM Studio: $FINAL_GGUF"

read -p "Нажмите Enter для завершения работы скрипта"
