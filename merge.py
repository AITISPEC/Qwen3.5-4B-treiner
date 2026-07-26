# merge.py
import sys
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.config import config


def list_dirs(path: Path):
	return [d for d in path.iterdir() if d.is_dir()]


def choose_dir(merge_dir: Path):
	dirs = list_dirs(merge_dir)
	if not dirs:
		print(f"В {merge_dir} нет подпапок.")
		sys.exit(1)
	print("Доступные папки:")
	for i, d in enumerate(dirs, 1):
		print(f"  {i}. {d.name}")
	while True:
		try:
			choice = input("Выберите номер: ")
			if not choice:
				return None
			idx = int(choice) - 1
			if 0 <= idx < len(dirs):
				return dirs[idx]
		except ValueError:
			pass
		print("Неверный ввод, попробуйте снова.")


def merge_lora(
	base_model_path: str,
	adapter_path: str,
	output_path: str,
	device_map: str = "auto",
	torch_dtype: str = "auto",
):
	print(f"Загрузка базовой модели из {base_model_path}")
	model = AutoModelForCausalLM.from_pretrained(
		base_model_path,
		device_map=device_map,
		torch_dtype=torch_dtype if torch_dtype != "auto" else None,
		trust_remote_code=True,
	)
	tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)

	print(f"Загрузка адаптера из {adapter_path}")
	model = PeftModel.from_pretrained(model, adapter_path)

	print("Слияние...")
	merged_model = model.merge_and_unload()

	print(f"Сохранение в {output_path}")
	out_dir = Path(output_path)
	if out_dir.exists():
		confirm = input(f"Папка {out_dir} существует. Перезаписать? (y/N): ")
		if confirm.lower() != "y":
			print("Отмена.")
			sys.exit(0)
	out_dir.mkdir(parents=True, exist_ok=True)
	merged_model.save_pretrained(out_dir)
	tokenizer.save_pretrained(out_dir)
	print("Готово.")


if __name__ == "__main__":
	merge_dir = Path(config.get("merge_dir", "./project/merge"))
	if not merge_dir.exists():
		print(f"Папка {merge_dir} не существует.")
		sys.exit(1)

	selected = choose_dir(merge_dir)
	if not selected:
		print("Выход.")
		sys.exit(0)

	adapter_path = selected / "weights"
	if not adapter_path.exists():
		print(f"В {selected} отсутствует папка weights/ с адаптером.")
		sys.exit(1)

	base_model_path = config.get("source_model_dir", "./project/model")
	if not Path(base_model_path).exists():
		print(f"Базовая модель не найдена: {base_model_path}")
		sys.exit(1)

	output_path = selected / "model"

	merge_lora(str(base_model_path), str(adapter_path), str(output_path))
