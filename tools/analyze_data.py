# analyze_data_final.py
import pickle
import pandas as pd
from config import config
from pathlib import Path
from collections import Counter
import numpy as np

# Загрузите ваш датасет
data_path = Path(config['data_dir']) / "ru_goemotions_metadata.pkl"
print(f"Загрузка из: {data_path}")

with open(data_path, 'rb') as f:
	data = pickle.load(f)

print(f"Тип корневого объекта: {type(data)}")

if isinstance(data, dict) and 'train' in data:
	print("\n" + "="*60)
	print("АНАЛИЗ RU-GO-EMOTIONS ДАТАСЕТА")
	print("="*60)

	# Получаем train данные
	train_df = pd.DataFrame(data['train'])
	print(f"\n📊 TRAIN SET: {len(train_df)} примеров")
	print(f"📋 Колонки: {train_df.columns.tolist()}")

	# 1. Основная информация
	print("\n1️⃣  ОСНОВНАЯ ИНФОРМАЦИЯ:")
	print(f"   Всего эмоций: {len(data['id2label'])}")

	print("\n   Список всех 28 эмоций:")
	for i in range(len(data['id2label'])):
		emotion = data['id2label'][i]
		print(f"   {i:2d}: {emotion}")

	# 2. Анализ меток
	print("\n2️⃣  АНАЛИЗ МЕТОК (MULTI-LABEL):")

	# Считаем все метки
	all_labels = []
	for labels_list in train_df['labels']:
		all_labels.extend(labels_list)

	emotion_counts = Counter(all_labels)
	total_labels = len(all_labels)

	print(f"   Всего присвоенных меток: {total_labels:,}")
	print(f"   Среднее меток на пример: {total_labels/len(train_df):.2f}")

	# 3. Распределение эмоций (ТОЛЬКО ЦИФРЫ - важная часть!)
	print("\n3️⃣  РАСПРЕДЕЛЕНИЕ ЭМОЦИЙ:")
	print("   " + "-" * 65)
	print("   ID | Эмоция                | Количество | % от меток | Текстов с эмоцией")
	print("   " + "-" * 65)

	stats = []
	for label_id in sorted(emotion_counts.keys()):
		emotion_name = data['id2label'].get(label_id, f"UNK_{label_id}")
		count = emotion_counts[label_id]

		# Процент от общего числа меток
		percent_of_labels = count / total_labels * 100

		# Количество текстов с этой эмоцией
		texts_with_emotion = sum(1 for labels_list in train_df['labels'] if label_id in labels_list)
		percent_of_texts = texts_with_emotion / len(train_df) * 100

		stats.append({
			'id': label_id,
			'emotion': emotion_name,
			'count': count,
			'percent_labels': percent_of_labels,
			'texts_with': texts_with_emotion,
			'percent_texts': percent_of_texts
		})

		print(f"   {label_id:3d} | {emotion_name:21s} | {count:10,} | {percent_of_labels:10.1f}% | {texts_with_emotion:6,} ({percent_of_texts:5.1f}%)")

	print("   " + "-" * 65)

	# 4. Топ-5 и низ-5 эмоций
	print("\n4️⃣  САМЫЕ ЧАСТЫЕ ЭМОЦИИ:")
	sorted_by_count = sorted(stats, key=lambda x: x['count'], reverse=True)
	for i, stat in enumerate(sorted_by_count[:5]):
		print(f"   {i+1}. {stat['emotion']}: {stat['count']:,} раз ({stat['percent_labels']:.1f}% от всех меток)")

	print("\n   САМЫЕ РЕДКИЕ ЭМОЦИИ:")
	sorted_by_count_asc = sorted(stats, key=lambda x: x['count'])
	for i, stat in enumerate(sorted_by_count_asc[:5]):
		print(f"   {i+1}. {stat['emotion']}: {stat['count']:,} раз ({stat['percent_labels']:.1f}% от всех меток)")

	# 5. ДИСБАЛАНС (главное!)
	print("\n" + "🔥" * 60)
	print("5️⃣  АНАЛИЗ ДИСБАЛАНСА (ВНИМАНИЕ!):")
	print("🔥" * 60)

	counts = [stat['count'] for stat in stats]
	if counts:
		max_count = max(counts)
		min_count = min(counts)
		max_emotion = sorted_by_count[0]['emotion']
		min_emotion = sorted_by_count_asc[0]['emotion']

		imbalance = max_count / min_count if min_count > 0 else float('inf')

		print(f"\n   🎯 САМЫЙ ЧАСТЫЙ КЛАСС: '{max_emotion}'")
		print(f"      • Встречается: {max_count:,} раз")
		print(f"      • В {sorted_by_count[0]['percent_texts']:.1f}% текстов")

		print(f"\n   🎯 САМЫЙ РЕДКИЙ КЛАСС: '{min_emotion}'")
		print(f"      • Встречается: {min_count:,} раз")
		print(f"      • В {sorted_by_count_asc[0]['percent_texts']:.1f}% текстов")

		print(f"\n   ⚖️  КОЭФФИЦИЕНТ ДИСБАЛАНСА: {imbalance:,.1f}x")
		print(f"      (самый частый / самый редкий)")

		print("\n   📊 ИНТЕРПРЕТАЦИЯ:")
		if imbalance > 1000:
			print("      🔴 КАТАСТРОФИЧЕСКИЙ ДИСБАЛАНС!")
			print("         Модель будет учить ТОЛЬКО самый частый класс!")
			print("         Это объясняет, почему модель предсказывает только одну эмоцию.")
		elif imbalance > 100:
			print("      🔴 ОЧЕНЬ СИЛЬНЫЙ ДИСБАЛАНС")
			print("         Модель будет сильно смещена к частым классам")
		elif imbalance > 50:
			print("      🟡 СИЛЬНЫЙ ДИСБАЛАНС")
			print("         Нужны срочные меры по балансировке")
		elif imbalance > 20:
			print("      🟡 ЗАМЕТНЫЙ ДИСБАЛАНС")
			print("         Рекомендуется использовать веса классов")
		elif imbalance > 10:
			print("      🟡 УМЕРЕННЫЙ ДИСБАЛАНС")
			print("         Можно попробовать веса классов")
		else:
			print("      🟢 ДИСБАЛАНС В ПРЕДЕЛАХ НОРМЫ")

	# 6. Количество меток на пример
	print("\n6️⃣  КОЛИЧЕСТВО МЕТОК НА ПРИМЕР:")

	label_counts = [len(labels) for labels in train_df['labels']]
	unique_counts = Counter(label_counts)

	print("   Распределение:")
	for num_labels in sorted(unique_counts.keys()):
		count = unique_counts[num_labels]
		percentage = count / len(train_df) * 100
		bar = "█" * int(percentage / 2)  # Визуализация
		print(f"   {num_labels:2d} меток: {count:6,} примеров ({percentage:5.1f}%) {bar}")

	# 7. Примеры текстов
	print("\n7️⃣  ПРИМЕРЫ ТЕКСТОВ:")

	# Находим примеры с разным количеством меток
	examples_to_show = []
	for num_labels in [1, 2, 3, 4]:
		examples = [i for i, labels in enumerate(train_df['labels']) if len(labels) == num_labels]
		if examples:
			idx = examples[0]
			examples_to_show.append((num_labels, idx))
			if len(examples_to_show) >= 3:  # Покажем 3 примера
				break

	for num_labels, idx in examples_to_show:
		print(f"\n   📝 Пример с {num_labels} меткой(ами):")
		text = train_df.iloc[idx]['texts']
		print(f"      Текст: {text[:100]}..." if len(text) > 100 else f"      Текст: {text}")
		print(f"      Метки: ", end="")
		for label_id in train_df.iloc[idx]['labels']:
			emotion = data['id2label'].get(label_id, f"UNK_{label_id}")
			print(f"{emotion} ({label_id}), ", end="")
		print()

	# 8. РЕКОМЕНДАЦИИ
	print("\n" + "💡" * 60)
	print("8️⃣  РЕКОМЕНДАЦИИ ДЛЯ ОБУЧЕНИЯ:")
	print("💡" * 60)

	print("\n   🎯 ЗАДАЧА: Multi-label классификация (28 эмоций)")
	print("      • Один текст → несколько эмоций одновременно")
	print("      • Каждая эмоция предсказывается независимо")

	print("\n   🔧 ТЕХНИЧЕСКИЕ ДЕТАЛИ:")
	print("      • Loss функция: BCEWithLogitsLoss (Binary Cross-Entropy)")
	print("      • Выходной слой: 28 нейронов (по одному на эмоцию)")
	print("      • Активация: Sigmoid для каждого нейрона")
	print("      • Порог предсказания: 0.3-0.5 (настроить на валидации)")

	if 'imbalance' in locals():
		if imbalance > 20:
			print(f"\n   ⚠️  КРИТИЧЕСКИ ВАЖНО! ДИСБАЛАНС {imbalance:.1f}x:")
			print("      🛠️  Использовать ВЕСА КЛАССОВ в loss функции!")
			print("\n      Пример кода для PyTorch:")
			print("      ```python")
			print("      # 1. Вычислить веса классов")
			print("      class_counts = []")
			print("      for label_id in range(len(id2label)):")
			print("          count = sum(1 for labels in train_labels if label_id in labels)")
			print("          class_counts.append(count)")
			print("      ")
			print("      # 2. Создать веса (обратно пропорционально частоте)")
			print("      class_counts_tensor = torch.tensor(class_counts, dtype=torch.float32)")
			print("      class_weights = 1.0 / class_counts_tensor")
			print("      class_weights = class_weights / class_weights.sum()  # нормализовать")
			print("      ")
			print("      # 3. Использовать в loss")
			print("      loss_fn = nn.BCEWithLogitsLoss(pos_weight=class_weights)")
			print("      ```")

			print("\n      🎯 Альтернативные стратегии:")
			print("      • Oversampling редких классов")
			print("      • Undersampling частых классов")
			print("      • Focal Loss (фокусируется на сложных примерах)")
			print("      • Class-balanced sampling")

		else:
			print("\n   ✅ Дисбаланс умеренный, можно обучать без весов")

	print("\n   📈 СОВЕТЫ ПО ОБУЧЕНИЮ:")
	print("      • Начните с маленького learning rate (1e-5)")
	print("      • Используйте раннюю остановку")
	print("      • Мониторьте метрики для каждого класса отдельно")
	print("      • F1-score (micro/macro) лучше accuracy для multi-label")

	print("\n" + "="*60)
	print("АНАЛИЗ ЗАВЕРШЕН")
	print("="*60)

	# 9. Сохраняем статистику
	stats_df = pd.DataFrame(stats)
	stats_df = stats_df.sort_values('count', ascending=False)
	stats_df.to_csv('emotion_statistics.csv', index=False)
	print(f"\n📁 Статистика сохранена в 'emotion_statistics.csv'")

else:
	print("❌ Неверный формат данных или нет ключа 'train'")
