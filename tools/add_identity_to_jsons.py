# tools/add_identity_to_jsons.py
import json
from pathlib import Path
import sys


def find_json_files():
	return list(Path(__file__).parent.glob("*.json"))


def choose_files(files):
	print("Доступные JSON-файлы для добавления:")
	for i, f in enumerate(files, 1):
		print(f"  {i}. {f.name}")
	print("  0. Добавить все")
	print("  q. Выход")
	while True:
		choice = (
			input("Введите номера через запятую, 0 для всех, или q: ").strip().lower()
		)
		if choice == "q":
			return None
		if choice == "0":
			return files
		try:
			indices = [int(x.strip()) - 1 for x in choice.split(",") if x.strip()]
			if all(0 <= i < len(files) for i in indices):
				return [files[i] for i in indices]
		except ValueError:
			pass
		print("Неверный ввод.")


def load_dialogs(file_path: Path):
	with open(file_path, "r", encoding="utf-8") as f:
		data = json.load(f)
	if not isinstance(data, list):
		raise ValueError(f"Файл {file_path} должен содержать массив.")
	return data


def process_dataset_file(file_path: Path, dialogs_to_add: list):
	with open(file_path, "r", encoding="utf-8") as f:
		data = json.load(f)
	if not isinstance(data, list):
		raise ValueError(f"Файл {file_path} не содержит массив.")
	data.extend(dialogs_to_add)
	with open(file_path, "w", encoding="utf-8") as f:
		json.dump(data, f, ensure_ascii=False, indent=2)


def main():
	if len(sys.argv) < 2:
		print("Использование: python add_identity_to_jsons.py <путь_к_датасету>")
		sys.exit(1)

	dataset_root = Path(sys.argv[1])
	if not dataset_root.exists():
		print(f"Папка {dataset_root} не существует.")
		sys.exit(1)

	source_files = find_json_files()
	if not source_files:
		print("В папке скрипта нет JSON-файлов.")
		return

	selected = choose_files(source_files)
	if selected is None:
		print("Выход.")
		return

	all_dialogs = []
	for f in selected:
		try:
			all_dialogs.extend(load_dialogs(f))
		except Exception as e:
			print(f"Ошибка загрузки {f.name}: {e}")
			return

	if not all_dialogs:
		print("Нет диалогов для добавления.")
		return

	dataset_files = list(dataset_root.rglob("*.json"))
	if not dataset_files:
		print(f"В {dataset_root} нет JSON-файлов.")
		return

	for file in dataset_files:
		try:
			process_dataset_file(file, all_dialogs)
			print(f"Обработан: {file.relative_to(dataset_root)}")
		except Exception as e:
			print(f"Ошибка {file}: {e}")

	print(f"Готово. Обработано {len(dataset_files)} файлов.")


if __name__ == "__main__":
	main()
