from src.config import progress_bar as bar

import time

print()
bar(4, "Загрузка модулей...", current=1)
import sys
from pathlib import Path

import pynvml
from colorama import Back, Fore, Style, init

init()
import torch

bar(4, "Загрузка модулей...", current=2)
from cli import ill_be_back

# ✅⚠️❌ℹ
from src.config import (
	clear_screen,
	error,
	header,
	info,
	progress_bar,
	rainbow_text,
	success,
	title,
	warning,
)

bar(4, "Загрузка модулей...", current=3)
try:
	import triton

	TRITON_AVAILABLE = True
except ImportError:
	TRITON_AVAILABLE = False
bar(4, "Загрузка модулей...", current=4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def check_triton():
	try:
		print(f"{Fore.GREEN}Triton:{Fore.RESET} {triton.__version__}")
	except ImportError:
		print(f"{Fore.YELLOW}Triton НЕ установлен.{Fore.RESET}")
	except Exception as e:
		print(f"{Fore.RED}Ошибка при проверке Triton:{Fore.RESET} {e}")


def check_pytorch():
	try:
		print(f"{Fore.GREEN}PyTorch:{Fore.RESET} {torch.__version__}")
	except Exception as e:
		print(f"{Fore.RED}Ошибка при проверке PyTorch:{Fore.RESET} {e}")
		return False
	return True


def check_cuda():
	if not torch.cuda.is_available():
		print(
			f"{Fore,YELLOW}CUDA НЕ доступен. GPU не обнаружен или драйверы не установлены.{Fore.RESET}"
		)
		return False
	print(f"{Fore.GREEN}CUDA: True:{Fore.RESET} {torch.version.cuda}")

	return True


def check_gpu():
	if not torch.cuda.is_available():
		print(f"{Fore.RED}GPU не обнаружен.{Fore.RESET}")
		return
	gpu_count = torch.cuda.device_count()
	print(f"\nКоличество GPU: {gpu_count}")

	for i in range(gpu_count):
		gpu_props = torch.cuda.get_device_properties(i)
		print(f"\n{Fore.GREEN}{gpu_props.name}{Fore.RESET}")
		print(f"  Вычислительные блоки (SM): {gpu_props.multi_processor_count}")
		print(f"  Архитектура (major.minor): {gpu_props.major}.{gpu_props.minor}")
		total_memory_gb = gpu_props.total_memory / (1024**3)
		print(f"  Общая память: {total_memory_gb:.2f} ГБ")


def benchmark_matmul(size, iterations=100, warmup=10):
	"""Бенчмарк для одного размера матрицы"""
	results = {}

	# Очистка памяти
	torch.cuda.empty_cache()

	# Создаем данные
	a_fp32 = torch.randn(size, size, device="cuda")
	b_fp32 = torch.randn(size, size, device="cuda")
	a_fp16 = a_fp32.half()
	b_fp16 = b_fp32.half()

	# 1. PyTorch FP32/TF32
	# Разогрев
	for _ in range(warmup):
		torch.mm(a_fp32, b_fp32)
	torch.cuda.synchronize()

	# Замер
	start = time.perf_counter()
	for _ in range(iterations):
		torch.mm(a_fp32, b_fp32)
	torch.cuda.synchronize()
	t_fp32 = time.perf_counter() - start

	# 2. PyTorch FP16
	torch.cuda.synchronize()
	start = time.perf_counter()
	for _ in range(iterations):
		torch.mm(a_fp16, b_fp16)
	torch.cuda.synchronize()
	t_fp16 = time.perf_counter() - start

	# Расчет TFLOPS
	flops_per_op = 2 * size**3
	total_flops = flops_per_op * iterations

	tflops_fp32 = total_flops / t_fp32 / 1e12
	tflops_fp16 = total_flops / t_fp16 / 1e12
	speedup_fp16 = t_fp32 / t_fp16

	results.update(
		{
			"size": size,
			"time_fp32": t_fp32,
			"time_fp16": t_fp16,
			"tflops_fp32": tflops_fp32,
			"tflops_fp16": tflops_fp16,
			"speedup_fp16": speedup_fp16,
		}
	)

	# 3. Triton (если доступен)
	if TRITON_AVAILABLE:

		@torch.compile
		def matmul_triton(x, y):
			return torch.matmul(x, y)

		# Разогрев для JIT
		for _ in range(warmup * 2):
			matmul_triton(a_fp32, b_fp32)
			matmul_triton(a_fp16, b_fp16)

		# FP32
		torch.cuda.synchronize()
		start = time.perf_counter()
		for _ in range(iterations):
			matmul_triton(a_fp32, b_fp32)
		torch.cuda.synchronize()
		t_triton_fp32 = time.perf_counter() - start

		# FP16
		torch.cuda.synchronize()
		start = time.perf_counter()
		for _ in range(iterations):
			matmul_triton(a_fp16, b_fp16)
		torch.cuda.synchronize()
		t_triton_fp16 = time.perf_counter() - start

		tflops_triton_fp32 = total_flops / t_triton_fp32 / 1e12
		tflops_triton_fp16 = total_flops / t_triton_fp16 / 1e12
		speedup_triton_fp16 = t_triton_fp32 / t_triton_fp16

		results.update(
			{
				"time_triton_fp32": t_triton_fp32,
				"time_triton_fp16": t_triton_fp16,
				"tflops_triton_fp32": tflops_triton_fp32,
				"tflops_triton_fp16": tflops_triton_fp16,
				"speedup_triton_fp16": speedup_triton_fp16,
				"speedup_vs_pytorch_fp32": t_fp32 / t_triton_fp32,
				"speedup_vs_pytorch_fp16": t_fp16 / t_triton_fp16,
			}
		)

	return results


def run_benchmarks(sizes):
	"""Запуск бенчмарков для нескольких размеров"""
	all_results = []

	for size in sizes:
		print(f"\n{Fore.YELLOW}Testing size{Fore.RESET} {size}x{size}")
		results = benchmark_matmul(size, iterations=50, warmup=5)
		all_results.append(results)

		# Вывод для этого размера
		print(
			f"  PyTorch FP32/TF32: {results['time_fp32']:.3f}s, {results['tflops_fp32']:.1f} TFLOPS"
		)
		print(
			f"  PyTorch FP16:      {results['time_fp16']:.3f}s, {results['tflops_fp16']:.1f} TFLOPS"
		)
		print(f"  Speedup FP16: {Fore.GREEN}{results['speedup_fp16']:.2f}x{Fore.RESET}")

		if TRITON_AVAILABLE and "time_triton_fp16" in results:
			print(
				f"  Triton FP16:       {results['time_triton_fp16']:.3f}s, {results['tflops_triton_fp16']:.1f} TFLOPS"
			)
			print(
				f"  Triton vs PyTorch FP16: {Fore.GREEN}{results['speedup_vs_pytorch_fp16']:.2f}x{Fore.RESET}"
			)

	return all_results


def print_summary_table(results):
	"""Вывод сводной таблицы"""
	print("\n" + "=" * 91)
	print(f"{Fore.GREEN}SUMMARY TABLE{Fore.RESET}")
	print("=" * 91)

	headers = [
		"Size",
		"PyTorch FP32",
		"PyTorch FP16",
		"Speedup",
		"Triton FP16",
		"Triton Speedup",
	]

	# Определяем ширину колонок
	col_widths = [6, 14, 14, 14, 14, 12]

	# Заголовок
	header = " | ".join(h.center(w) for h, w in zip(headers, col_widths))
	print(header)
	print("-" * len(header))

	# Данные
	for r in results:
		size = r["size"]
		pytorch_fp32_tflops = f"{r['tflops_fp32']:.1f}"
		pytorch_fp16_tflops = f"{r['tflops_fp16']:.1f}"
		speedup = f"{r['speedup_fp16']:.2f}x"

		if TRITON_AVAILABLE and "tflops_triton_fp16" in r:
			triton_fp16_tflops = f"{r['tflops_triton_fp16']:.1f}"
			triton_speedup = f"{r['speedup_vs_pytorch_fp16']:.2f}x"
		else:
			triton_fp16_tflops = "N/A"
			triton_speedup = "N/A"

		row = [
			str(size),
			pytorch_fp32_tflops,
			pytorch_fp16_tflops,
			speedup,
			triton_fp16_tflops,
			triton_speedup,
		]

		print(" | ".join(item.center(w) for item, w in zip(row, col_widths)))

	print("=" * 92)


def find_optimal_size(results):
	"""Поиск оптимального размера для Tensor Cores"""
	best_fp16_speedup = 0
	best_fp16_tflops = 0
	best_size = 0

	for r in results:
		if r["speedup_fp16"] > best_fp16_speedup:
			best_fp16_speedup = r["speedup_fp16"]
			best_fp16_tflops = r["tflops_fp16"]
			best_size = r["size"]

	print("\n" + "=" * 29)
	print(f"{Fore.GREEN}OPTIMAL SIZE FOR TENSOR CORES{Fore.RESET}")
	print("=" * 29)
	print(f"Best size: {best_size}x{best_size}")
	print(f"FP16 Speedup: {best_fp16_speedup:.2f}x")
	print(f"FP16 TFLOPS: {best_fp16_tflops:.1f}")
	return best_size


def tests_sizes():
	# Размеры для тестирования (степени двойки и близкие к ним)
	sizes = [1024, 2048, 4096, 8192]

	# Запускаем бенчмарки
	print(f"\n{Fore.YELLOW}Testing sizes:{Fore.RESET} {sizes}")
	all_results = run_benchmarks(sizes)

	# Выводим таблицу
	print_summary_table(all_results)

	# Находим оптимальный размер
	find_optimal_size(all_results)

	# Дополнительно: сравниваем с теоретическим максимумом
	print("\n" + "=" * 20)
	print(f"{Fore.GREEN}PERFORMANCE ANALYSIS{Fore.RESET}")
	print("=" * 20)

	# Теоретический максимум для RTX 3070
	theoretical_fp32 = 20.3  # TFLOPS
	theoretical_fp16 = 81.6  # TFLOPS

	print(f"\nTheoretical FP32 TFLOPS: {theoretical_fp32:.1f}")
	print(f"Theoretical FP16 TFLOPS: {theoretical_fp16:.1f}")

	# Находим лучший результат по TFLOPS
	best_result = max(all_results, key=lambda x: x["tflops_fp16"])
	efficiency = (best_result["tflops_fp16"] / theoretical_fp16) * 100

	print(
		f"\nBest achieved FP16 TFLOPS: {best_result['tflops_fp16']:.1f}"
		f"at size {best_result['size']}"
	)
	print(f"Tensor Core efficiency: {efficiency:.1f}%")

	print("\n" + "=" * 91)


def system_info():
	print(
		f"{Fore.GREEN}TF32 enabled:{Fore.RESET}"
		f"{torch.backends.cuda.matmul.allow_tf32}\n"
	)
	print(f"{Fore.GREEN}Python:{Fore.RESET} {sys.version.split()[0]}")
	print("-" * 33)
	check_pytorch()
	print("-" * 33)
	check_triton()
	print("-" * 33)
	check_cuda()
	print("-" * 33)
	check_gpu()
	print("-" * 33)


def test():
	print()
	print("=" * 61)
	print("MATRIX SIZE BENCHMARK - FINDING OPTIMAL SIZE FOR TENSOR CORES")
	print("=" * 61)
	print()
	system_info()
	tests_sizes()
	if torch.cuda.is_available():
		torch.cuda.empty_cache()
		torch.cuda.synchronize()
		torch.cuda.ipc_collect()


if __name__ == "__main__":
	system_info()
	test()
