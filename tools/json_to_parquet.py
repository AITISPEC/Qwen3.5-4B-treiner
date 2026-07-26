# tools/json_to_parquet.py
import json
import pandas as pd
from pathlib import Path
import sys


def collect_json_files(root: Path):
	return list(root.rglob("*.json"))


def load_json(file_path: Path):
	with open(file_path, "r", encoding="utf-8") as f:
		data = json.load(f)
	if not isinstance(data, list):
		raise ValueError(f"Файл {file_path} не содержит массив.")
	return data


def json_to_parquet(input_dir: Path, output_path: Path):
	json_files = collect_json_files(input_dir)
	if not json_files:
		print(f"В {input_dir} нет JSON-файлов.")
		return

	all_rows = []
	for file in json_files:
		try:
			rows = load_json(file)
			all_rows.extend(rows)
			print(f"Загружен: {file.relative_to(input_dir)}")
		except Exception as e:
			print(f"Ошибка в {file}: {e}")

	if not all_rows:
		print("Нет данных для сохранения.")
		return

	df = pd.DataFrame(all_rows)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	df.to_parquet(output_path, index=False)
	print(f"Сохранён {output_path}, строк: {len(df)}, колонок: {len(df.columns)}")


if __name__ == "__main__":
	if len(sys.argv) < 2:
		print("Использование: python json_to_parquet.py <входная_папка_с_JSON>")
		sys.exit(1)

	input_dir = Path(sys.argv[1])
	if not input_dir.exists():
		print(f"Папка {input_dir} не существует.")
		sys.exit(1)

	output_path = Path(__file__).parent / "train.parquet"
	json_to_parquet(input_dir, output_path)
