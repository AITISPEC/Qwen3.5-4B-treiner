# train.py
from src.config import progress_bar as bar

ma = False
if __name__ == "__main__":
	ma = True
import time

tt = lambda: time.time()
tot = tt()
from colorama import Back, Fore, Style, init

init()
bar(9, "Загрузка модулей...", current=1)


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

import os

os.environ["NVCC_FLAGS"] = "-Xptxas --disable-info"
os.environ["TRITON_AUTOTUNE_LEVEL"] = "1"
if ma:
	print(ts(st, "os"))

import sys

if ma:
	print(ts(st, "sys"))

import math

if ma:
	print(ts(st, "math"))

import pickle

if ma:
	print(ts(st, "pickle"))
bar(9, "Загрузка модулей...", current=2)
import yaml

if ma:
	print(ts(st, "yaml"))

import numpy as np

if ma:
	print(ts(st, "numpy"))

from pathlib import Path

if ma:
	print(ts(st, "pathlib"))

import warnings

if ma:
	print(ts(st, "warnings"))
bar(9, "Загрузка модулей...", current=3)
import signal

if ma:
	print(ts(st, "signal"))

from tqdm import tqdm

if ma:
	print(ts(st, "tqdm"))

if ma:
	try:
		from config import (
			config,
			success,
			info,
			warning,
			error,
		)
	except Exception as e:
		error(f"Ошибка загрузки конфига: {e}")
	print(ts(st, "config"))
else:
	try:
		from src.config import config, success, info, warning, error
	except Exception as e:
		error(f"Ошибка загрузки конфига: {e}")

if not config.get("epochs") or not config.get("max_len"):
	error("Пропущены обязательные поля конфига (epochs, max_len)")
bar(9, "Загрузка модулей...", current=4)

from liger_kernel.transformers import LigerCrossEntropyLoss

if ma:
	print(ts(st, "liger_kernel"))
bar(9, "Загрузка модулей...", current=5)

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

if ma:
	print(ts(st, "torch"))

bar(9, "Загрузка модулей...", current=6)

from transformers import (
	AutoTokenizer,
	AutoModelForCausalLM,
	get_cosine_schedule_with_warmup,
)

if ma:
	print(ts(st, "transformers"))

bar(9, "Загрузка модулей...", current=7)

from peft import LoraConfig, get_peft_model

if ma:
	print(ts(st, "peft"))

bar(9, "Загрузка модулей...", current=8)

if ma:
	print("\n" + ts(tot, "Общее время импортов") + "\n")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# ======================= ПАРАМЕТРЫ =======================
EPOCHS = int(config.get("epochs"))
MAX_LEN = int(config.get("max_len"))
BATCH_SIZE = int(config.get("batch_size"))
ACCUMULATION_STEPS = int(config.get("accumulation_steps"))
LEARNING_RATE = float(config.get("learning_rate"))
WEIGHT_DECAY = float(config.get("weight_decay"))
NUM_WORKERS = int(config.get("num_workers"))
MODEL_NAME = config["source_model_dir"]
OUTPUT_DIR = Path(config["final_model_dir"])
CHECKPOINTS_DIR = Path(config["checks_dir"])
LOG_DIR = Path(config["logs_dir"])

LORA_R = int(config.get("lora_r"))
LORA_ALPHA = int(config.get("lora_alpha"))
LORA_DROPOUT = float(config.get("lora_dropout"))
LORA_MODULES = config.get("lora_modules")
LORA_BIAS = config.get("lora_bias")
LORA_TASK_TYPE = config.get("lora_task_type")


# ======================= ВЫБОР БАЗОВОЙ МОДЕЛИ =======================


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
	default_model = MODEL_NAME

	if not merged:
		print("Слитых моделей не найдено. Используется исходная модель.")
		return default_model

	print("\nДоступные базовые модели:")
	print(f"  0. Исходная модель: {default_model}")
	for i, path in enumerate(merged, 1):
		print(f"  {i}. {path.name} (слитая модель)")

	while True:
		try:
			choice = input(
				"Нажмите Enter для исходной, или выберите номер из списка: "
			).strip()

			if not choice:
				return default_model

			idx = int(choice) - 1
			if 0 <= idx < len(merged):
				return str(merged[idx] / "model")
		except ValueError:
			pass
		print("Неверный ввод, попробуйте снова.")


# ======================= ДАТАСЕТ =======================
class PhysicsDataset(Dataset):
	def __init__(self, prompts, responses, tokenizer, max_len):
		self.prompts = prompts
		self.responses = responses
		self.tokenizer = tokenizer
		self.max_len = max_len

	def __len__(self):
		return len(self.prompts)

	def __getitem__(self, idx):
		prompt = self.prompts[idx]
		response = self.responses[idx]

		# Токенизируем промпт и ответ строго раздельно, чтобы точно знать их длину
		prompt_tokens = self.tokenizer(prompt, add_special_tokens=True)
		# Для ответа отключаем добавление BOS токена, но сохраняем EOS (конец строки)
		response_tokens = self.tokenizer(
			response + self.tokenizer.eos_token, add_special_tokens=False
		)

		input_ids = prompt_tokens["input_ids"] + response_tokens["input_ids"]
		attention_mask = [1] * len(input_ids)

		# Создаем labels: для промпта ставим -100, для ответа оставляем как есть
		labels = [-100] * len(prompt_tokens["input_ids"]) + response_tokens["input_ids"]

		# Обрезаем, если текст превышает max_len
		if len(input_ids) > self.max_len:
			input_ids = input_ids[: self.max_len]
			attention_mask = attention_mask[: self.max_len]
			labels = labels[: self.max_len]

		# Применяем ручной паддинг до max_length
		padding_len = self.max_len - len(input_ids)
		if padding_len > 0:
			input_ids += [self.tokenizer.pad_token_id] * padding_len
			attention_mask += [0] * padding_len
			labels += [
				-100
			] * padding_len  # Важно: паддинг в лоссе тоже игнорируем (-100)

		return {
			"input_ids": torch.tensor(input_ids, dtype=torch.long),
			"attention_mask": torch.tensor(attention_mask, dtype=torch.long),
			"labels": torch.tensor(labels, dtype=torch.long),
		}


# ======================= ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ =======================


def print_parameters(test_mode):
	try:
		info("Параметры обучения:")
		lora_modules_str = ", ".join(config.get("lora_modules", []))
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Epochs:             {Style.BRIGHT}{Fore.YELLOW if test_mode else Fore.GREEN}{'1' if test_mode else EPOCHS}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Max Length:         {Style.BRIGHT}{MAX_LEN}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Batch Size:         {Style.BRIGHT}{BATCH_SIZE}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Accumulation Steps: {Style.BRIGHT}{ACCUMULATION_STEPS}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Learning Rate:      {Style.BRIGHT}{LEARNING_RATE}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Weight Decay:       {Style.BRIGHT}{WEIGHT_DECAY}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} FP32 Precision:     {Style.BRIGHT}{Fore.GREEN if config.get('fp32') else Fore.RED}{config.get('fp32')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Use Triton:         {Style.BRIGHT}{Fore.GREEN if config.get('use_triton') else Fore.RED}{config.get('use_triton')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Num Workers:        {Style.BRIGHT}{Fore.YELLOW if test_mode else Fore.GREEN}{'1' if test_mode else NUM_WORKERS}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} Warmup Percent:     {Style.BRIGHT}{config.get('warmup_percent')}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} LoRA R:             {Style.BRIGHT}{LORA_R}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} LoRA Alpha:         {Style.BRIGHT}{LORA_ALPHA}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} LoRA Dropout:       {Style.BRIGHT}{LORA_DROPOUT}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} LoRA Modules:       {Style.BRIGHT}{lora_modules_str}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} LoRA Bias:          {Style.BRIGHT}{LORA_BIAS}{Style.RESET_ALL}"
		)
		print(
			f"{Fore.GREEN} [CONFIG]{Fore.RESET} LoRA Task Type:     {Style.BRIGHT}{LORA_TASK_TYPE}{Style.RESET_ALL}\n"
		)
	except Exception as e:
		error(f"Критическая ошибка: {e}")
		traceback.print_exc()


# ======================= ТРЕНЕР (CausalLM) =======================
class CausalLMTrainer:
	def __init__(
		self,
		model,
		tokenizer,
		train_loader,
		val_loader,
		device,
		optimizer,
		scheduler,
		config,
		checkpoint_interval,
		total_steps,
		test_mode=False,
	):
		self.model = model
		self.tokenizer = tokenizer
		self.train_loader = train_loader
		self.val_loader = val_loader
		self.device = device
		self.optimizer = optimizer
		self.scheduler = scheduler
		self.config = config
		self.test_mode = test_mode

		self.epochs = 1 if test_mode else config["epochs"]
		self.accumulation_steps = config["accumulation_steps"]
		self.checkpoints_dir = Path(config["checks_dir"])
		self.output_dir = Path(config["final_model_dir"])
		self.log_dir = Path(config["logs_dir"])
		self.bests_dir = Path(config["bests_dir"])

		self.checkpoint_interval = checkpoint_interval
		self.total_steps = total_steps
		self.checkpoint_save_percent = config.get("checkpoint_save_percent", 10)
		self.checkpoint_step_interval = max(
			1, int(self.total_steps * self.checkpoint_save_percent / 100.0)
		)
		self.global_step = 0
		self.best_loss = float("inf")
		self.writer = SummaryWriter(self.log_dir)
		# self.criterion = nn.CrossEntropyLoss(ignore_index=-100)
		self.criterion = LigerCrossEntropyLoss(ignore_index=-100)
		# self.criterion = torch.compile(LigerCrossEntropyLoss(ignore_index=-100))

		signal.signal(signal.SIGINT, self._emergency_save)
		signal.signal(signal.SIGTERM, self._emergency_save)

	def _emergency_save(self, signum=None, frame=None):
		emergency_dir = Path(self.config["temp_dir"]) / "emergency"
		emergency_dir.mkdir(parents=True, exist_ok=True)
		subdir = emergency_dir / f"step_{self.global_step}"
		self.model.save_pretrained(subdir)
		self.tokenizer.save_pretrained(subdir)
		tqdm.write(f"[!] Emergency save at step {self.global_step} -> {subdir}")
		if signum is not None:
			sys.exit(0)

	def train_epoch(self, epoch):
		self.model.train()
		total_loss = 0
		progress_bar = tqdm(
			self.train_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Train]"
		)
		self.optimizer.zero_grad()

		for step, batch in enumerate(progress_bar):
			input_ids = batch["input_ids"].to(self.device)
			attention_mask = batch["attention_mask"].to(self.device)
			labels = batch["labels"].to(self.device)

			with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
				outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
				logits = outputs.logits
				shift_logits = logits[..., :-1, :]  # без .contiguous()
				shift_labels = labels[..., 1:]  # без .contiguous()
				loss = self.criterion(
					shift_logits.reshape(-1, self.model.config.vocab_size),
					shift_labels.reshape(-1),
				)

			if (
				loss is None
				or torch.isnan(loss)
				or torch.isinf(loss)
				or loss.item() == 0
			):
				self.optimizer.zero_grad()
				continue

			loss = loss / self.accumulation_steps
			loss.backward()

			if (step + 1) % self.accumulation_steps == 0 or (step + 1) == len(
				self.train_loader
			):
				self._optimizer_step()
				current_loss_val = loss.item() * self.accumulation_steps
				self._log_metrics(current_loss_val)
				self._maybe_save_checkpoint(epoch)

			total_loss += loss.item() * self.accumulation_steps
			progress_bar.set_postfix(
				{"loss": f"{loss.item() * self.accumulation_steps:.4f}"}
			)

		return total_loss / len(self.train_loader)

	def validate(self, epoch):
		self.model.eval()
		total_loss = 0
		with torch.no_grad():
			for batch in tqdm(
				self.val_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Val]"
			):
				input_ids = batch["input_ids"].to(self.device)
				attention_mask = batch["attention_mask"].to(self.device)
				labels = batch["labels"].to(self.device)

				outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
				logits = outputs.logits
				shift_logits = logits[..., :-1, :]  # без .contiguous()
				shift_labels = labels[..., 1:]  # без .contiguous()
				loss = self.criterion(
					shift_logits.reshape(-1, self.model.config.vocab_size),
					shift_labels.reshape(-1),
				)
				total_loss += loss.item()

		avg_loss = total_loss / len(self.val_loader)
		perplexity = math.exp(avg_loss) if avg_loss < 10 else float("inf")
		tqdm.write(f"Val Loss: {avg_loss:.4f}, Perplexity: {perplexity:.2f}")
		self.writer.add_scalar("val/loss", avg_loss, epoch)
		self.writer.add_scalar("val/perplexity", perplexity, epoch)
		return avg_loss, perplexity

	def _optimizer_step(self):
		torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
		self.optimizer.step()
		self.optimizer.zero_grad()
		self.scheduler.step()
		self.global_step += 1

	def _log_metrics(self, current_loss):
		alpha = 0.9
		if not hasattr(self, "smoothed_loss") or self.smoothed_loss is None:
			self.smoothed_loss = current_loss
		else:
			self.smoothed_loss = alpha * self.smoothed_loss + (1 - alpha) * current_loss

		self.writer.add_scalar("train/loss", self.smoothed_loss, self.global_step)
		self.writer.add_scalar(
			"train/lr", self.scheduler.get_last_lr()[0], self.global_step
		)

	def _maybe_save_checkpoint(self, epoch):
		"""Сохраняет чекпоинт, если прошло checkpoint_step_interval шагов или достигнут конец."""
		# Используем вычисленный интервал из процентов
		if (self.global_step % self.checkpoint_step_interval == 0) or (
			self.global_step == self.total_steps
		):
			self._save_checkpoint(epoch, self.global_step)

	def _save_checkpoint(self, epoch, step):
		checkpoint_dir = self.checkpoints_dir / f"step_{step}"
		checkpoint_dir.mkdir(parents=True, exist_ok=True)
		self.model.save_pretrained(checkpoint_dir)
		self.tokenizer.save_pretrained(checkpoint_dir)
		tqdm.write(f"Checkpoint saved: {checkpoint_dir}")

	def save_best_model(self, val_loss, epoch):
		if val_loss < self.best_loss:
			self.best_loss = val_loss
			if not self.test_mode:
				self.model.save_pretrained(self.output_dir)
				self.tokenizer.save_pretrained(self.output_dir)
				best_subdir = self.bests_dir / f"epoch_{epoch+1}_loss_{val_loss:.4f}"
				self.model.save_pretrained(best_subdir)
				self.tokenizer.save_pretrained(best_subdir)
				print(f"Best model saved (loss: {val_loss:.4f}) to {best_subdir}")

	def train(self):
		for epoch in range(self.epochs):
			train_loss = self.train_epoch(epoch)
			val_loss, _ = self.validate(epoch)
			self.save_best_model(val_loss, epoch)

			if not self.test_mode:
				epoch_dir = self.checkpoints_dir / f"epoch_{epoch+1}"
				self.model.save_pretrained(epoch_dir)
				self.tokenizer.save_pretrained(epoch_dir)

		self.writer.close()
		return {"best_loss": self.best_loss}


# ======================= ОСНОВНАЯ ФУНКЦИЯ ОБУЧЕНИЯ =======================
def train(test_mode=False, test_sample_size=100):
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	MODEL_NAME = select_base_model()

	data_path = Path(config["data_dir"]) / "data.pkl"
	if not data_path.exists():
		error(f"Файл данных не найден: {data_path}")
		return
	print()
	info(f"Устройство: {device}")
	info(f"Модель: {MODEL_NAME}")
	info(f"Данные: {data_path}")
	print_parameters(test_mode)

	with open(data_path, "rb") as f:
		processed_data = pickle.load(f)

	train_prompts = processed_data["train"]["prompts"]
	train_responses = processed_data["train"]["responses"]
	val_prompts = processed_data["val"]["prompts"]
	val_responses = processed_data["val"]["responses"]

	if test_mode:
		train_prompts = train_prompts[:test_sample_size]
		train_responses = train_responses[:test_sample_size]
		val_prompts = val_prompts[: max(10, test_sample_size // 10)]
		val_responses = val_responses[: max(10, test_sample_size // 10)]

	tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
	if tokenizer.pad_token is None:
		tokenizer.pad_token = tokenizer.eos_token

	train_dataset = PhysicsDataset(train_prompts, train_responses, tokenizer, MAX_LEN)
	val_dataset = PhysicsDataset(val_prompts, val_responses, tokenizer, MAX_LEN)

	train_loader = DataLoader(
		train_dataset,
		batch_size=BATCH_SIZE,
		shuffle=True,
		num_workers=1 if test_mode else NUM_WORKERS,
		pin_memory=True,
	)
	val_loader = DataLoader(
		val_dataset,
		batch_size=BATCH_SIZE,
		shuffle=False,
		num_workers=1 if test_mode else NUM_WORKERS,
		pin_memory=True,
	)

	torch.cuda.empty_cache()

	from transformers import BitsAndBytesConfig

	bnb_config = BitsAndBytesConfig(
		load_in_4bit=True,
		bnb_4bit_compute_dtype=torch.float16,
		bnb_4bit_use_double_quant=True,
		bnb_4bit_quant_type="nf4",
	)

	torch.backends.cuda.enable_flash_sdp(False)

	model = AutoModelForCausalLM.from_pretrained(
		MODEL_NAME,
		quantization_config=bnb_config,
		device_map="cuda",
		trust_remote_code=True,
		# attn_implementation="flash_attention_2",
	)
	model.config.use_cache = False
	model.gradient_checkpointing_enable()
	# model.gradient_checkpointing_disable()

	lora_config = LoraConfig(
		r=LORA_R,
		lora_alpha=LORA_ALPHA,
		target_modules=LORA_MODULES,
		lora_dropout=LORA_DROPOUT,
		bias=LORA_BIAS,
		task_type=LORA_TASK_TYPE,
	)
	model = get_peft_model(model, lora_config)
	model.print_trainable_parameters()

	optimizer = AdamW(
		model.parameters(),
		lr=LEARNING_RATE,
		weight_decay=WEIGHT_DECAY,
		eps=1e-8,  # Стабилизирует деление при обновлении весов
		betas=(0.9, 0.95),  # Быстрее гасит прошлые аномальные градиенты)
	)

	# 1. Считаем, сколько всего БАТЧЕЙ выдаст DataLoader за одну эпоху
	batches_per_epoch = len(train_loader)

	# Safe-получение параметров из конфига (работает и с ["training"], и напрямую)
	cfg_source = config.get("training", config)

	acc_steps = cfg_source.get("accumulation_steps")
	epochs = cfg_source.get("epochs")
	warmup_pct = cfg_source.get("warmup_percent")

	# 2. Считаем, сколько ОБНОВЛЕНИЙ ВЕСОВ (глобальных шагов) будет за ОДНУ эпоху
	steps_per_epoch = batches_per_epoch // acc_steps
	if steps_per_epoch == 0:
		steps_per_epoch = 1

	# 3. Общее количество шагов за все эпохи
	total_steps = (
		steps_per_epoch
		if test_mode
		else math.ceil(len(train_loader) * epochs // acc_steps)
	)
	checkpoint_interval = max(
		1, int(total_steps * config["checkpoint_save_percent"] / 100)
	)

	# 4. Динамический расчет вармапа
	warmup_steps = max(1, int(warmup_pct * total_steps))

	print()
	info(f"Элементов в DataLoader (батчей): {batches_per_epoch}")
	info(f"Глобальных шагов за эпоху: {steps_per_epoch}")
	info(f"Всего шагов обучения (total_steps): {total_steps}")
	info(f"Шагов разогрева (warmup_steps): {warmup_steps}")

	# Передаем правильные значения в планировщик
	scheduler = get_cosine_schedule_with_warmup(
		optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
	)

	trainer = CausalLMTrainer(
		model=model,
		tokenizer=tokenizer,
		train_loader=train_loader,
		val_loader=val_loader,
		device=device,
		optimizer=optimizer,
		scheduler=scheduler,
		config=config,
		test_mode=test_mode,
		checkpoint_interval=checkpoint_interval,
		total_steps=total_steps,
	)

	results = trainer.train()
	return results


# ======================= МЕНЮ И ЗАПУСК =======================
def training_menu():
	print(
		f"\n{Style.BRIGHT}1.{Style.RESET_ALL} Полное обучение ({EPOCHS} эпох, все данные)"
	)
	print(
		f"{Style.BRIGHT}2.{Style.RESET_ALL} Тестовый режим (1 эпоха, ограниченные данные)"
	)
	print(f"{Style.BRIGHT}3.{Style.RESET_ALL} Настроить параметры обучения")
	print(f"{Style.BRIGHT}4.{Style.RESET_ALL} Назад в главное меню")
	print()

	while True:
		choice = input(f"{Fore.CYAN}Выберите режим [1-4]: {Style.RESET_ALL}").strip()
		if choice == "1":
			return False, None
		elif choice == "2":
			test_size = input(
				f"{Fore.YELLOW}Примеров для теста (по умолчанию 500): {Style.RESET_ALL}"
			).strip()
			test_size = int(test_size) if test_size.isdigit() else 500
			return True, test_size
		elif choice == "3":
			print(f"\n{Fore.YELLOW}Текущие параметры обучения:{Style.RESET_ALL}")
			print(f"  • Модель: {MODEL_NAME}")
			print(f"  • Эпохи: {EPOCHS}")
			print(f"  • Batch size: {BATCH_SIZE}")
			print(f"  • Learning rate: {LEARNING_RATE}")
			print(f"  • Max length: {MAX_LEN}")
			print("\nДля изменения параметров отредактируйте файл: config.yaml")
			input(f"\n{Fore.CYAN}Нажмите Enter для продолжения...{Style.RESET_ALL}")
			continue
		elif choice == "4":
			return None, None
		else:
			error("Неверный выбор. Введите 1, 2, 3 или 4.")


def start_train():
	try:
		bar(9, "Загрузка модулей...", current=9)
		print("\n=== ОБУЧЕНИЕ QWEN3.5-4B НА ФИЗИКЕ ===\n")
		test_mode, test_size = training_menu()
		if test_mode is None:
			print("Выход...")
			return
		train(test_mode=test_mode, test_sample_size=test_size)
	except KeyboardInterrupt:
		tqdm.write("\nПрервано пользователем")
	except Exception as e:
		error(f"Ошибка: {e}")
		import traceback

		traceback.print_exc()


if __name__ == "__main__":
	start_train()
