# cli.py

ma = False
if __name__ == "__main__":
	ma = True
	import tools.dell

import time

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


st = tt()
if ma:
	print()

if ma:
	print(ts(st, "time"))
if ma:
	print(ts(st, "colorama"))

import os

if ma:
	print(ts(st, "os"))

from src.config import (
	clear_screen,
	config,
	create_folders,
	error,
	header,
	info,
	progress_bar,
	rainbow_text,
	success,
	title,
	warning,
)

if ma:
	print(ts(st, "config"))

import sys

if ma:
	print(ts(st, "sys"))

import pickle

import gc

if ma:
	print(ts(st, "gc"))

if ma:
	print(ts(st, "pickle"))

import yaml

if ma:
	print(ts(st, "yaml"))

from pathlib import Path

if ma:
	print(ts(st, "pathlib"))

from typing import Any, List

if ma:
	print(ts(st, "typing"))

import traceback

if ma:
	print(ts(st, "traceback"))

if ma:
	print("\n" + ts(tot, "Общее время импортов") + "\n")


def ill_be_back():
	try:
		if not input(f"\n{Fore.MAGENTA} Enter, чтобы вернуться: {Style.RESET_ALL}\n"):
			cli()
	except Exception as e:
		error(e)
		traceback.print_exc()
		cli()


def colors():
	clear_screen()
	header(rainbow_text("З Д Е С Ь  Б Ы Л А  D E E P  S E E K 🌈"))
	print(
		f"{Style.BRIGHT}{Fore.RED}     <3 {Fore.CYAN}АлХиМиК КоДа"
		f"{Fore.YELLOW} + {Fore.GREEN}ПоЭт дАнНыХ{Fore.RED} <3{Style.RESET_ALL}\n"
	)
	print(Fore.RED + "Красный текст")
	print(Fore.GREEN + "Зелёный текст")
	print(Fore.YELLOW + "Жёлтый текст")
	print(Fore.BLUE + "Синий текст")
	print(Fore.MAGENTA + "Пурпурный текст")
	print(Fore.CYAN + "Голубой текст")
	print(Fore.WHITE + "Белый текст")
	print(Fore.RESET)

	print(Back.RED + "На красном фоне")
	print(Back.GREEN + "На зелёном фоне")
	print(Back.YELLOW + "На жёлтом фоне")
	print(Back.RESET)

	print(Style.DIM + "Тусклый текст")
	print(Style.NORMAL + "Обычный текст")
	print(Style.BRIGHT + "Яркий текст")
	print(Style.RESET_ALL)
	ill_be_back()


def print_table(
	headers: List[str],
	data: List[List[Any]],
	title: str = None,
	align: str = "left",
	padding: int = 1,
	border: bool = True,
):
	col_widths = []
	for i, header in enumerate(headers):
		max_width = len(str(header))
		for row in data:
			max_width = max(max_width, len(str(row[i])))
		col_widths.append(max_width + padding)

	if title:
		print(Fore.BLUE + Style.BRIGHT + f"\n{title.upper()}")
		print(Style.RESET_ALL)

	header_parts = []
	for i, header in enumerate(headers):
		if align == "right":
			header_parts.append(f"{header:>{col_widths[i]}}")
		elif align == "center":
			header_parts.append(f"{header:^{col_widths[i]}}")
		else:
			header_parts.append(f"{header:<{col_widths[i]}}")

	header_row = "".join(header_parts)
	print(Fore.CYAN + Style.BRIGHT + header_row)
	Style.RESET_ALL

	if border:
		separator = "-" * len(header_row)
		print(Fore.YELLOW + separator)
		Style.RESET_ALL

	for row in data:
		row_parts = []
		for i, item in enumerate(row):
			item_str = str(item)
			if align == "right":
				row_parts.append(f"{item_str:>{col_widths[i]}}")
			elif align == "center":
				row_parts.append(f"{item_str:^{col_widths[i]}}")
			else:
				row_parts.append(f"{item_str:<{col_widths[i]}}")
		row_str = "".join(row_parts)
		print(Fore.WHITE + row_str)
		Style.RESET_ALL

	print(Style.RESET_ALL)


def extract_tables_from_meta(meta_data):
	tables = {}
	splits = meta_data.get("splits", {})
	if not splits:
		return tables

	# 1. Таблица размеров сплитов
	headers = ["Разбиение", "Размер"]
	data = []
	for name, info in splits.items():
		data.append([name, info.get("size", 0)])
	tables["splits"] = {"headers": headers, "data": data}

	# 2. Агрегированная статистика по темам (без подтем)
	all_topics = set()
	topic_counts = {}
	for info in splits.values():
		topics = info.get("topics", {})
		all_topics.update(topics.keys())
		for t, c in topics.items():
			topic_counts[t] = topic_counts.get(t, 0) + c

	top_topics = sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)[:5]

	headers = ["Параметр", "Значение"]
	data = [
		["Уникальных топиков", len(all_topics)],
		["Топ-5 топиков", ""],
	]
	for i, (t, c) in enumerate(top_topics, 1):
		data.append([f"  {i}. {t}", c])

	tables["topics_stats"] = {"headers": headers, "data": data}

	return tables


def check_meta():
	try:
		yaml_path = Path(config["data_dir"]) / "data.yaml"
		if not yaml_path.exists():
			error(f"Файл метаданных не найден: {yaml_path}")
			ill_be_back()
			return

		with open(yaml_path, "r", encoding="utf-8") as f:
			meta_data = yaml.safe_load(f)

		print(f"\n✅ Метаданные загружены из {Fore.GREEN}{yaml_path}{Fore.RESET}\n")

		tables = extract_tables_from_meta(meta_data)
		for table_name, table_data in tables.items():
			if "headers" not in table_data or "data" not in table_data:
				continue
			print_table(
				headers=table_data["headers"],
				data=table_data["data"],
				title=table_name,
				align="left",
				padding=1,
				border=True,
			)
			print()

		print(f"Общий размер датасета: {meta_data.get('total_examples', 0)}")

	except Exception as e:
		error(f"Ошибка: {e}")
		traceback.print_exc()
	ill_be_back()


def data():
	try:
		from src.data import data_start

		data_start()
	except Exception as e:
		error(f"Критическая ошибка: {e}")
		traceback.print_exc()


def start_learning():
	try:
		from src.train import start_train

		start_train()
	except Exception as e:
		error(f"Критическая ошибка: {e}")
		traceback.print_exc()
	ill_be_back()


def sys_info():
	try:
		from tools.test_matrix import system_info

		system_info()
	except Exception as e:
		error(f"Критическая ошибка: {e}")
		traceback.print_exc()
	ill_be_back()


def matrix_info():
	try:
		from tools.test_matrix import test

		test()
	except Exception as e:
		error(f"Критическая ошибка: {e}")
		traceback.print_exc()
	ill_be_back()


def change_parameters():
	try:
		progress_bar(3, "Запускаю настройку параметров...")
		success("Параметры установлены!")
		lora_modules_str = ", ".join(config.get("lora_modules", []))
		print("Параметры обучения:")
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Epochs:             {Style.BRIGHT}{config.get('epochs')} {Fore.YELLOW}# 1 для теста{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Max Length:         {Style.BRIGHT}{config.get('max_len')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Batch Size:         {Style.BRIGHT}{config.get('batch_size')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Accumulation Steps: {Style.BRIGHT}{config.get('accumulation_steps')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Learning Rate:      {Style.BRIGHT}{config.get('learning_rate')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Weight Decay:       {Style.BRIGHT}{config.get('weight_decay')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} FP32 Precision:     {Style.BRIGHT}{config.get('fp32')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Use Triton:         {Style.BRIGHT}{config.get('use_triton')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Num Workers:        {Style.BRIGHT}{config.get('num_workers')} {Fore.YELLOW}# 1 для теста{Style.RESET_ALL}"
		)

		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Warmup Percent:     {Style.BRIGHT}{config.get('warmup_percent')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} LoRA R:             {Style.BRIGHT}{config.get('lora_r')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} LoRA Alpha:         {Style.BRIGHT}{config.get('lora_alpha')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} LoRA Dropout:       {Style.BRIGHT}{config.get('lora_dropout')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} LoRA Modules:       {Style.BRIGHT}{lora_modules_str}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} LoRA Bias:          {Style.BRIGHT}{config.get('lora_bias')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} LoRA Task Type:     {Style.BRIGHT}{config.get('lora_task_type')}{Style.RESET_ALL}"
		)
	except Exception as e:
		error(f"Критическая ошибка: {e}")
		traceback.print_exc()
	ill_be_back()


def check_logs():
	try:
		progress_bar(3, "Ищем логи...")
		folder = Path(config["logs_dir"])
		if any(folder.iterdir()):
			success(f"Логи найдены: {folder}")
			files = [item.name for item in folder.iterdir() if item.is_file()]
			if files:
				print("Файлы логов:\n")
				for file_name in files:
					success(f"  {file_name}")
			else:
				warning("В папке нет файлов (только подпапки).")
		else:
			warning(f"Папка пуста: {Fore.YELLOW}{folder}")
			error(f"Логи отсутствуют: {Fore.YELLOW}{folder}")
	except Exception as e:
		error(f"Ошибка: {e}")
		traceback.print_exc()
	ill_be_back()


def menu(options):
	for i, option in enumerate(options, 1):
		print(f"{Style.BRIGHT} \n{i}. {option}")
	choice = input(f"\n{Fore.MAGENTA} Или Enter для выхода: {Style.RESET_ALL}")
	print()
	if choice.lower() == "c":
		colors()
		return
	if not choice:
		warning("Выход...")
		return None
	if choice.isdigit() and 1 <= int(choice) <= len(options):
		return int(choice)
	else:
		error("Неверный ввод!")
		return menu(options)


def cli():
	try:
		header("Добро пожаловать в систему обучения!")
		create_folders()
		options = [
			"Создать метаданные",
			"Посмотреть метаданные",
			"Логи и мониторинг",
			"Информация о системе",
			"Тест матриц",
			"Параметры обучения",
			"Запустить обучение",
			"Слияние",
		]
		choice = menu(options)
		if choice:
			choice -= 1
			print()
			info(f"Выбрано: {options[choice]}{Style.RESET_ALL}")
			if choice == 0:
				data()
			elif choice == 1:
				check_meta()
			elif choice == 2:
				check_logs()
			elif choice == 3:
				sys_info()
			elif choice == 4:
				matrix_info()
			elif choice == 5:
				change_parameters()
			elif choice == 6:
				start_learning()
			elif choice == 7:
				from tools.merge import start_merge

				start_merge()
		else:
			gc.collect()
	except Exception as e:
		error(f"Ошибка: {e}")
		traceback.print_exc()


if __name__ == "__main__":
	cli()
