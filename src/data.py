# data.py
from src.config import progress_bar as bar

ma = False
if __name__ == "__main__":
	ma = True
import time

bar(6, "Загрузка модулей...", current=1)
tt = lambda: time.time()
tot = tt()
from colorama import Back, Fore, Style, init

init()


def ts(t, n):
	v = float(format(tt() - t, ".2f"))
	cp = ""
	if v <= 0.3:
		cp = f"{Fore.GREEN}{v}"
	if v > 0.3 and v <= 1.2:
		cp = f"{Fore.YELLOW}{v}"
	if v > 1.2:
		cp = f"{Fore.RED}{v}"
	c = f"{n}: {cp} сек{Fore.RESET}"
	return c


bar(6, "Загрузка модулей...", current=2)
st = tt()
if ma:
	print()

import os

if ma:
	print(ts(st, "os"))

import pickle

if ma:
	print(ts(st, "pickle"))

import random

if ma:
	print(ts(st, "random"))

from collections import Counter

if ma:
	print(ts(st, "collections"))
bar(6, "Загрузка модулей...", current=3)
from typing import Any, Dict, List, Tuple

if ma:
	print(ts(st, "typing"))

from pathlib import Path

if ma:
	print(ts(st, "pathlib"))

import yaml

if ma:
	print(ts(st, "yaml"))

from src.config import (
	clear_screen,
	config,
	error,
	header,
	info,
	progress_bar,
	success,
	title,
	warning,
)

if ma:
	print(ts(st, "config"))
bar(6, "Загрузка модулей...", current=4)
import pandas as pd

if ma:
	print(ts(st, "pandas"))
bar(6, "Загрузка модулей...", current=5)
from sklearn.model_selection import train_test_split

if ma:
	print(ts(st, "sklearn"))
bar(6, "Загрузка модулей...", current=6)
if ma:
	print("\n" + ts(tot, "Общее время импортов") + "\n")

# ======================= ЗАГРУЗКА ФИЗИЧЕСКОГО ДАТАСЕТА =======================


def load_physics_data():
	path = Path(config["dataset_dir"]) / "train.parquet"
	if not path.exists():
		raise FileNotFoundError(f"Датасет не найден: {path}")
	df = pd.read_parquet(path)
	df = df.dropna(subset=["message_1", "message_2"])
	return df


def prepare_physics_splits(df, test_size=0.2, random_state=42, stratify=True):
	"""Стратифицированное разбиение по sub_topic с возможностью отключения."""
	df["sub_topic"] = df["sub_topic"].fillna("general")

	use_stratify = stratify
	if use_stratify:
		group_counts = df["sub_topic"].value_counts()
		small_groups = group_counts[group_counts < 2].index.tolist()
		if small_groups:
			warning(f"Обнаружены редкие подтемы. Объединяем в 'other'.")
			df.loc[df["sub_topic"].isin(small_groups), "sub_topic"] = "other"

		# Повторная проверка после объединения
		group_counts = df["sub_topic"].value_counts()
		if any(group_counts < 2):
			use_stratify = False
			warning("Стратификация отключена: всё ещё есть классы с <2 образцами.")

		min_group_size = group_counts.min()
		n_classes = len(group_counts)
		test_abs = int(len(df) * test_size)
		if min_group_size < 2 or test_abs < n_classes:
			use_stratify = False

	if use_stratify:
		stratify_col = df["sub_topic"]
	else:
		stratify_col = None
		warning(
			"Стратификация отключена (слишком мало данных или редкие классы). Используется случайное разбиение."
		)

	train_df, val_df = train_test_split(
		df, test_size=test_size, random_state=random_state, stratify=stratify_col
	)

	# Второе разбиение (val/test)
	if use_stratify and val_df["sub_topic"].nunique() > 1:
		val_counts = val_df["sub_topic"].value_counts()
		if all(val_counts >= 2):
			stratify_val = val_df["sub_topic"]
		else:
			stratify_val = None
	else:
		stratify_val = None

	val_df, test_df = train_test_split(
		val_df, test_size=0.5, random_state=random_state, stratify=stratify_val
	)
	return train_df, val_df, test_df


def create_prompt_and_response(row):
	topic = row["topic"] if pd.notna(row["topic"]) else "физика"
	sub_topic = row["sub_topic"] if pd.notna(row["sub_topic"]) else "общее"
	user_msg = row["message_1"] if pd.notna(row["message_1"]) else ""
	expert_msg = row["message_2"] if pd.notna(row["message_2"]) else ""
	prompt = f"Ты — эксперт по физике. Тема: {topic}. Подтема: {sub_topic}. Пользователь спрашивает: {user_msg}. Дай развернутый ответ:"
	return prompt, expert_msg


def prepare_processed_data(train_df, val_df, test_df):
	def process_split(df):
		prompts, responses = [], []
		for _, row in df.iterrows():
			p, r = create_prompt_and_response(row)
			prompts.append(p)
			responses.append(r)
		return {"prompts": prompts, "responses": responses}

	return {
		"train": process_split(train_df),
		"val": process_split(val_df),
		"test": process_split(test_df),
	}


def get_topic_stats(df, col):
	return df[col].value_counts().to_dict()


def save_metadata(meta_data: Dict, output_path: str):
	with open(output_path, "w", encoding="utf-8") as f:
		yaml.dump(
			meta_data, f, allow_unicode=True, default_flow_style=False, sort_keys=False
		)


def save_processed_data(processed_data: Dict, pkl_path: str):
	with open(pkl_path, "wb") as f:
		pickle.dump(processed_data, f, protocol=pickle.HIGHEST_PROTOCOL)


# ======================= МЕНЮ И ЗАПУСК =======================


def data_menu():
	header("Система создания метаданных для физического датасета")
	isTestMode = False
	test_sample_size = None

	choice = input(
		f"{Style.BRIGHT}Введите 1, {Fore.YELLOW}тестовый режим{Fore.RESET}\n"
		f"\nВведите 2, {Fore.YELLOW}полный режим обучения{Fore.RESET}\n\n"
		f"{Fore.MAGENTA}или Enter возврата в меню: {Style.RESET_ALL}"
	)
	print()
	if not choice:
		warning("Выход...")
		return None, None
	if choice.isdigit() and 1 <= int(choice) <= 2:
		isTestMode = choice == "1"
		while True:
			try:
				test_sample_size = int(input("Выберите процент от данных для теста: "))
				if test_sample_size > 0:
					break
				else:
					print("Число должно быть > 0")
			except ValueError:
				print("Введите целое число!")
		return isTestMode, test_sample_size
	else:
		error("Неверный ввод!")
		return data_menu()


def data_start():
	isTestMode, test_sample_size = data_menu()
	if isTestMode is None:
		from cli import cli

		cli()
		return

	output_path = Path(config["data_dir"]) / "data.yaml"
	pkl_path = Path(config["data_dir"]) / "data.pkl"

	try:
		progress_bar(3, "✓ Загрузка данных")
		df = load_physics_data()

		if isTestMode and test_sample_size:
			sample_frac = test_sample_size / 100.0
			df = df.sample(frac=sample_frac, random_state=42)

		train_df, val_df, test_df = prepare_physics_splits(df, stratify=not isTestMode)
		processed_data = prepare_processed_data(train_df, val_df, test_df)

		meta_data = {
			"splits": {
				"train": {
					"size": len(train_df),
					"topics": get_topic_stats(train_df, "topic"),
				},
				"val": {
					"size": len(val_df),
					"topics": get_topic_stats(val_df, "topic"),
				},
				"test": {
					"size": len(test_df),
					"topics": get_topic_stats(test_df, "topic"),
				},
			},
			"total_examples": len(train_df) + len(val_df) + len(test_df),
			"dataset_type": "physics",
		}

		save_metadata(meta_data, output_path)
		save_processed_data(processed_data, pkl_path)

		success("Метаданные созданы!")
		print(f"  - Train: {len(train_df)}")
		print(f"  - Val:   {len(val_df)}")
		print(f"  - Test:  {len(test_df)}")

	except Exception as e:
		error(f"Ошибка: {e}")
		import traceback

		traceback.print_exc()
	finally:
		from cli import ill_be_back

		ill_be_back()


if __name__ == "__main__":
	data_start()
