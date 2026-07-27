from pathlib import Path
from src.config import (
	config,
	success,
	info,
	warning,
	error,
)
from colorama import Fore
import shutil
import msvcrt

folders = [
	Path(config["checks_dir"]),
	Path(config["final_model_dir"]),
	Path(config["logs_dir"]),
	Path(config["temp_dir"]),
	Path("./__pycache__"),
	Path("./src/__pycache__"),
	Path("./tools/__pycache__"),
	Path("./.vs"),
]
print()
for folder_path in folders:
	print(f"{Fore.YELLOW}{folder_path}{Fore.RESET}")
print()
warning("ENTER для удаления  или  ESC для пропуска...")

# Ожидаем нажатия Enter или Esc
should_delete = False
while True:
	if msvcrt.kbhit():  # Проверяем, нажата ли клавиша
		char = msvcrt.getch()

		if char == b"\x1b":  # Код клавиши ESC в байтах
			info("Удаление пропущено.")
			break
		elif char == b"\r":  # Код клавиши ENTER в байтах
			warning("Начинаю удаление...")
			should_delete = True
			break

# Удаляем только если был нажат Enter
if should_delete:
	for folder_path in folders:
		if folder_path.exists() and folder_path.is_dir():
			for item in folder_path.iterdir():
				if item.is_dir():
					shutil.rmtree(item)
					success(f"Удалено: {item}")
				else:
					item.unlink()
					success(f"Удалено: {item}")

# Код ниже продолжит работу в обоих случаях
