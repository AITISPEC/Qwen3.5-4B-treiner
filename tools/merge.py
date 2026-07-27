# merge.py
from src.config import progress_bar as bar
import sys
import os

bar(5, "Загрузка модулей...", current=1)
from pathlib import Path
import torch

bar(5, "Загрузка модулей...", current=2)
from peft import PeftModel

bar(5, "Загрузка модулей...", current=3)
from transformers import AutoModelForCausalLM, AutoTokenizer

bar(5, "Загрузка модулей...", current=4)
from src.config import (
	config,
	success,
	info,
	warning,
	error,
)
from colorama import Fore
from cli import ill_be_back
import gc
import psutil
import warnings
import shutil

bar(5, "Загрузка модулей...", current=5)
print()

os.environ["HF_HOME"] = config.get("temp_dir")
warnings.filterwarnings(
	"ignore", message=".*Ensure that unallocated cpu memory exceeds.*"
)


def list_dirs(path: Path):
	return [d for d in path.iterdir() if d.is_dir()]


def choose_dir(merge_dir: Path):
	dirs = list_dirs(merge_dir)
	if not dirs:
		warning(f"В {merge_dir} нет подпапок.")
		ill_be_back()
	success("Доступные папки:")
	for i, d in enumerate(dirs, 1):
		print(f"  {i}. {d.name}")
	while True:
		try:
			print()
			choice = input("Выберите номер: ")
			if not choice:
				return None
			idx = int(choice) - 1
			if 0 <= idx < len(dirs):
				return dirs[idx]
		except ValueError:
			pass
		warning("Неверный ввод, попробуйте снова.")


def get_folder_size(path, ignore_dirs=None):
	if ignore_dirs is None:
		ignore_dirs = {".git"}
	total = 0
	path = Path(path)
	# Используем os.walk – он позволяет управлять списком подпапок
	for root, dirs, files in os.walk(path):
		# Удаляем из списка dirs те, которые нужно игнорировать – os.walk не зайдёт в них
		dirs[:] = [d for d in dirs if d not in ignore_dirs]
		for file in files:
			file_path = Path(root) / file
			total += file_path.stat().st_size
	return total


def get_shard_size(required: int) -> str | None:
	"""
	Определяет оптимальный размер шарда на основе доступной видеопамяти и ОЗУ.

	Аргументы:
																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																	required (int): Требуемый размер в байтах (как минимум для сохранения).

	Возвращает:
																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																																	str | None: Строка вида "XGB" если нужно задать max_shard_size, иначе None.
	"""
	# Получаем доступную видеопамять (если есть CUDA)
	if torch.cuda.is_available():
		total_vram = torch.cuda.get_device_properties(0).total_memory
		free_vram = torch.cuda.memory_allocated(0)  # занято
		free_vram = total_vram - free_vram
	else:
		free_vram = 0

	available_ram = psutil.virtual_memory().available

	# 1. Если видеопамяти достаточно – не задаём max_shard_size (стандартное поведение)
	if free_vram >= required:
		success(
			f"Видеопамяти достаточно ({free_vram // (1024**3)} ГБ >= {required // (1024**3)} ГБ). Шардирование не задаётся."
		)
		return None

	# 2. Видеопамяти мало, но ОЗУ хватает – задаём шард размером = required (не более 20 ГБ)
	if available_ram >= required:
		shard_size_bytes = required
		shard_size_gb = shard_size_bytes // (1024**3)
		shard_size = f"{shard_size_gb}GB"
		success(
			f"Оперативной памяти достаточно ({available_ram // (1024**3)} ГБ >= {required // (1024**3)} ГБ). Установлен лимит шарда: {shard_size}"
		)
		return shard_size

	# 3. Не хватает ни видеопамяти, ни ОЗУ – сохраняем без шардов (рискованно)
	warning(
		f"Недостаточно памяти! Видео: {free_vram // (1024**3)} ГБ, ОЗУ: {available_ram // (1024**3)} ГБ, требуется: {required // (1024**3)} ГБ. "
		"Сохраняем без шардирования (может вызвать ошибку)."
	)
	return None


def merge_lora(
	base_model_path: str,
	adapter_path: str,
	output_path: str,
	device_map: str = "auto",
	dtype: str = "auto",
):
	out_dir = Path(output_path)

	print()
	info("Проверка свободного места на диске...")
	if (out_dir.parent).exists():
		base_size = get_folder_size(base_model_path)
		adapter_size = get_folder_size(adapter_path)
		required = (base_size + adapter_size) * 1.5
		free_space = shutil.disk_usage(out_dir.parent).free

		if free_space < required:
			required_gb = required // (1024**3)
			free_gb = free_space // (1024**3)
			warning(
				f"Недостаточно места! Требуется ~{required_gb} ГБ, доступно {free_gb} ГБ."
			)
			confirm = input("Продолжить? (y/N): ")
			if confirm.lower() != "y":
				ill_be_back()
		else:
			success(
				f"Места достаточно: {free_space // (1024**3)} ГБ свободно, требуется ~{required // (1024**3)} ГБ."
			)

	shard_size = get_shard_size(base_size * 1.25)

	if out_dir.exists():
		confirm = input(f"Папка {out_dir} существует. Перезаписать? (y/N): ")
		if confirm.lower() != "y":
			print("Отмена.")
			sys.exit(0)

	info(f"Загрузка модели из {base_model_path}")
	model = AutoModelForCausalLM.from_pretrained(
		base_model_path,
		device_map=device_map,
		dtype=dtype if dtype != "auto" else None,
		trust_remote_code=True,
	)
	tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)

	print()
	info(f"Загрузка адаптера из {adapter_path}")
	model = PeftModel.from_pretrained(model, adapter_path)

	info(f"Слияние и сохранение в {output_path}")
	merged_model = model.merge_and_unload()
	# merged_model = merged_model.to("cpu")

	save_kwargs = {
		"safe_serialization": True,
		"save_original_format": True,
	}
	if shard_size is not None:
		save_kwargs["save_original_format"] = False
		save_kwargs["max_shard_size"] = shard_size

	merged_model.save_pretrained(out_dir, **save_kwargs)
	tokenizer.save_pretrained(out_dir)

	print()
	info("Очистка оперативной и видеопамяти...")
	if "merged_model" in locals():
		del merged_model
	if "tokenizer" in locals():
		del tokenizer
	if "model" in locals():
		del model
	gc.collect()
	gc.collect()
	if torch.cuda.is_available():
		torch.cuda.empty_cache()
		torch.cuda.synchronize()
		torch.cuda.ipc_collect()

	success("Готово!")
	ill_be_back()


def start_merge():
	merge_dir = Path(config.get("merge_dir"))
	if not merge_dir.exists():
		warning(f"Папка {merge_dir} не существует.")
		ill_be_back()

	selected = choose_dir(merge_dir)
	if not selected:
		warning("Ничего не выбрано.")
		ill_be_back()

	adapter_path = selected / "weights"
	if not adapter_path.exists():
		warning(f"В {selected} отсутствует папка weights/ с адаптером.")
		ill_be_back()

	base_model_path = select_base_model()
	if base_model_path is None:
		warning(f"Модель не найдена: {base_model_path}")
		ill_be_back()

	output_path = selected / "model"

	merge_lora(str(base_model_path), str(adapter_path), str(output_path))


def get_available_merged_models():
	"""Возвращает список путей к папкам в merge_dir, которые содержат model/config.json."""
	merge_dir = Path(config.get("merge_dir", "./project/merge"))
	if not merge_dir.exists():
		return []
	candidates = []
	for subdir in merge_dir.iterdir():
		if subdir.is_dir():
			model_dir = subdir / "model"
			if (model_dir / "config.json").exists():
				candidates.append(subdir)
	return sorted(
		candidates, key=lambda p: p.name, reverse=True
	)  # сортировка по дате (убывание)


def select_base_model():
	"""Интерактивное меню выбора базовой модели."""
	merged = get_available_merged_models()
	default_model = config.get("source_model_dir")

	if not merged:
		info("Слитых моделей не найдено. Используется исходная модель.")
		return default_model

	print()
	success("Доступные модели:")
	print(f"  0. Исходная: {default_model}")
	for i, path in enumerate(merged, 1):
		print(f"  {i}. Слитая: {path.name}")

	while True:
		try:
			choice = input(
				f"\n{Fore.YELLOW}Нажмите Enter для исходной, или выберите номер из списка: {Fore.RESET}"
			).strip()

			if not choice:
				return default_model

			idx = int(choice) - 1
			if 0 <= idx < len(merged):
				return str(merged[idx] / "model")
		except ValueError:
			pass
		warning("Неверный ввод, попробуйте снова.")


if __name__ == "__main__":
	start_merge()
