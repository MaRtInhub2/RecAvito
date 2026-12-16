"""Запуск всего пайплайна с нуля: сплиты -> кандидаты и фичи -> обучение -> answer.csv."""
import os

# Отключаем лишнюю многопоточность BLAS до импорта numpy/implicit, чтобы не было конфликта с OpenMP
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "8"

from src import features, infer, splits, train


def main() -> None:
    print("1/4 Сплиты и i2i-графы...")
    splits.run()

    print("\n2/4 Генерация кандидатов (6 источников) и сборка признаков...")
    features.run()

    print("\n3/4 Обучение моделей ранжирования и подбор весов бленда...")
    train.run()

    print("\n4/4 Инференс на полной 28-дневной истории и проверка answer.csv...")
    infer.run()


if __name__ == "__main__":
    main()
