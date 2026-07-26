from pathlib import Path
from src.config import config
import shutil

folders = [
	Path(config["checks_dir"]),
	Path(config["logs_dir"]),
	Path(config["final_model_dir"]),
	Path(config["temp_dir"]),
	Path("./__pycache__"),
	Path("./src/__pycache__"),
	Path("./tools/__pycache__"),
	Path("./bot/__pycache__"),
	Path("./ND/__pycache__"),
	Path("./.vs"),
]

for folder_path in folders:
	print(f"\n{folder_path}")

input("\nУдалить всё в этих папках?")

for folder_path in folders:
	if folder_path.exists() and folder_path.is_dir():
		for item in folder_path.iterdir():
			if item.is_dir():
				shutil.rmtree(item)  # удаляет папку со всем содержимым
				print(f"\nУдалено: {item}")
			else:
				item.unlink()  # удаляет файл
				print(f"\nУдалено: {item}")
