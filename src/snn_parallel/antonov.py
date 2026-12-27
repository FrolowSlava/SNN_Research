"""Вычислительное ядро для рабочих процессов NumPy.

Источник — notebooks/Antonov_Model_STDP-ALL_LTD_MNIST_Noise.ipynb,
SHA-256 4287cbf5c8a1d303afdd8d13f8438c417290a9182713891994e9695e6400c07f.
Нумерация ячеек с нуля. Определения перенесены статически, без выполнения
блокнота. В evaluate две дополнительные строки сохраняют готовый ответ
и суммы по группам во время стимула. Отображение tqdm отключено в workers.
"""

import hashlib
import json
import struct
from functools import partial

import brian2 as b2
import numpy as np
from sklearn.metrics import confusion_matrix
from tqdm import tqdm as _tqdm


tqdm = partial(_tqdm, disable=True)

# Ячейка 3
NEURONS_PER_CLASS = 10
PRESENT_MS = 350
REST_MS = 150
DT_MS = 0.1
b2.prefs.codegen.target = "numpy"
b2.defaultclock.dt = DT_MS * b2.ms


# Ячейка 10
class OriginalAntonovModel:

    def __init__(self, classes, seed):

        b2.start_scope()
        b2.defaultclock.dt = DT_MS * b2.ms
        b2.seed(int(seed))

        self.classes = list(classes)
        self.n_e = len(classes) * NEURONS_PER_CLASS

        # Входной слой: 784 пуассоновских нейрона.
        self.poisson = b2.PoissonGroup(
            784,
            rates=np.zeros(784) * b2.Hz,
            name="poissongroup"
        )

        # Возбуждающий слой.
        eq_e = """
        dv/dt = (ge*(0*mV-v) + gi*(-100*mV-v) + (-60*mV-v))/(100*ms) : volt
        dvt/dt = (-52*mV-vt)/(150*ms) : volt
        dge/dt = -ge/(5*ms) : 1
        dgi/dt = -gi/(10*ms) : 1
        v2 : volt
        """

        self.e = b2.NeuronGroup(
            self.n_e,
            eq_e,
            threshold="v > v2",
            reset="""
            v = -65*mV
            vt += 3*mV
            """,
            refractory=5*b2.ms,
            method="euler",
            name="neurongroup"
        )

        self.e.v = -80*b2.mV
        self.e.vt = -52*b2.mV
        self.e.v2 = -52*b2.mV

        # Тормозной слой.
        eq_i = """
        dv/dt = (ge*(0*mV-v) + (-60*mV-v))/(10*ms) : volt
        dge/dt = -ge/(5*ms) : 1
        """

        self.i = b2.NeuronGroup(
            self.n_e,
            eq_i,
            threshold="v > -40*mV",
            reset="v = -45*mV",
            refractory=2*b2.ms,
            method="euler",
            name="neurongroup_1"
        )

        self.i.v = -80*b2.mV

        # Обучаемые синапсы входного слоя.
        eq_s = """
        w : 1
        lr1 : 1
        lr2 : 1
        dApre/dt = -Apre/(20*ms) : 1 (event-driven)
        dApost/dt = -Apost/(20*ms) : 1 (event-driven)
        """

        on_pre = """
        ge_post += w
        Apre += 0.0005
        w = clip(w + lr1*Apost, 0, 0.05)
        """

        on_post = """
        Apost += -0.000525
        w = clip(w + lr2*Apre, 0, 0.05)
        """

        self.s1 = []

        for group_no in range(3):

            target = self.e[
                group_no*10:(group_no+1)*10
            ]

            syn = b2.Synapses(
                self.poisson,
                target,
                eq_s,
                on_pre=on_pre,
                on_post=on_post,
                method="euler",
                name=("synapses" if group_no == 0 else f"synapses_{group_no}")
            )

            syn.connect()
            syn.w = "rand()*0.05"
            syn.lr1 = 1
            syn.lr2 = 1

            self.s1.append(syn)

        # Возбуждающие -> тормозные.
        self.s2 = b2.Synapses(
            self.e,
            self.i,
            "w : 1",
            on_pre="ge_post += w",
            name="synapses_3"
        )

        self.s2.connect(j="i")
        self.s2.delay = "rand()*10*ms"
        self.s2.w = 3

        # Тормозные -> возбуждающие.
        self.s3 = b2.Synapses(
            self.i,
            self.e,
            "w : 1",
            on_pre="gi_post += w",
            name="synapses_4"
        )

        self.s3.connect(condition="i != j")
        self.s3.delay = "rand()*5*ms"
        self.s3.w = 3 / self.n_e

        # Монитор выходных импульсов.
        self.monitor = b2.SpikeMonitor(
            self.e,
            record=False,
            name="spikemonitor"
        )

        self.network = b2.Network(
            self.poisson,
            self.e,
            self.i,
            self.s2,
            self.s3,
            self.monitor,
            *self.s1,
            name="network"
        )

        self.network.run(
            0*b2.ms,
            namespace={}
        )

    # Предъявление одного изображения.
    def present(self, image):

        before = np.asarray(
            self.monitor.count[:],
            dtype=np.int64
        ).copy()

        self.poisson.rates = (
            np.asarray(image, dtype=np.float64)
            * b2.Hz
        )

        self.network.run(
            PRESENT_MS*b2.ms,
            namespace={}
        )

        after = np.asarray(
            self.monitor.count[:],
            dtype=np.int64
        ).copy()

        self.poisson.rates = (
            np.zeros(784)*b2.Hz
        )

        self.network.run(
            REST_MS*b2.ms,
            namespace={}
        )

        return after - before

    # Локальное обучение.
    def train(self, images, labels):

        for x, label in tqdm(
            zip(images, labels),
            total=len(labels),
            desc="Обучение",
            leave=False
        ):

            self.e.v2 = "vt"

            class_no = self.classes.index(
                int(label)
            )

            for j, syn in enumerate(self.s1):

                syn.lr1 = 1
                syn.lr2 = (
                    1 if j == class_no else -1
                )

            self.present(x)

    # Тестирование.
    def evaluate(self, images, labels):

        self.e.v2 = -52*b2.mV

        for syn in self.s1:
            syn.lr1 = 0
            syn.lr2 = 0

        truth = []
        predicted = []
        self.responses = []

        silents = 0
        ties = 0

        for x, label in tqdm(
            zip(images, labels),
            total=len(labels),
            desc="Тестирование",
            leave=False
        ):

            neuron_counts = self.present(x)

            class_counts = np.asarray([
                neuron_counts[
                    j*10:(j+1)*10
                ].sum()
                for j in range(3)
            ])

            if class_counts.sum() == 0:
                silents += 1

            if (
                class_counts == class_counts.max()
            ).sum() > 1:
                ties += 1

            predicted.append(
                self.classes[
                    int(np.argmax(class_counts))
                ]
            )

            truth.append(int(label))
            self.responses.append((truth[-1], int(predicted[-1]), class_counts.tolist()))

        truth = np.asarray(truth)
        predicted = np.asarray(predicted)

        cm = confusion_matrix(
            truth,
            predicted,
            labels=self.classes
        )

        return {
            "accuracy": float(
                np.mean(truth == predicted)
            ),
            "silence_pct": (
                100*silents/len(truth)
            ),
            "ties_pct": (
                100*ties/len(truth)
            ),
            "correct_by_class": (
                np.diag(cm).astype(int).tolist()
            ),
            "cm": cm
        }


# Ячейка 12
def clean_rates(pixels):
    """Историческое кодирование: p/4 Гц. Дробные зашумлённые пиксели сохраняются."""
    pixels = np.asarray(pixels)
    if pixels.shape[-2:] != (28, 28) or pixels.ndim != 3:
        raise ValueError("Ожидается массив MNIST размера (N, 28, 28).")
    if not np.isfinite(pixels).all() or np.any((pixels < 0) | (pixels > 255)):
        raise ValueError("Ожидаются конечные интенсивности в диапазоне [0, 255].")
    dtype = np.float32 if pixels.dtype == np.uint8 else np.float64
    return pixels.reshape(-1, 784).astype(dtype) / 4.0


def noisy_pixels(pixels, noise_type, sigma, z, *, noise_space):
    """Добавляем шум в нормализованные пиксели до перевода в частоты."""
    pixels = np.asarray(pixels)
    if not np.isfinite(pixels).all() or np.any((pixels < 0) | (pixels > 255)):
        raise ValueError("Ожидаются конечные интенсивности в диапазоне [0, 255].")
    if noise_space != "svhn_centered":
        raise ValueError("Ожидается нормализация SVHN в диапазоне [-1, 1].")
    if noise_type not in ("gaussian", "multiplicative"):
        raise ValueError(f"Неизвестный вид шума: {noise_type}.")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Уровень шума должен быть конечным и неотрицательным.")
    if sigma == 0:
        # Используем исходные пиксели без численной погрешности обратного преобразования.
        return pixels.copy()
    z = np.asarray(z)
    if z.shape != pixels.shape or not np.isfinite(z).all():
        raise ValueError("Поле стандартного нормального шума должно совпадать с входом.")

    x = pixels.astype(np.float64) / 127.5 - 1.0
    if noise_type == "gaussian":
        x_noisy = x + sigma * z
    else:
        x_noisy = x * (1.0 + sigma * z)
    return (np.clip(x_noisy, -1.0, 1.0) + 1.0) * 127.5


# Ячейка 15
CHECKPOINT_PHASE = "post_training"


def _json_bytes(value):
    """Единое представление конфигурации для сравнения и контрольной суммы."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False
    ).encode("utf-8")


def _array_digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        data = np.ascontiguousarray(array)
        digest.update(_json_bytes([data.shape, data.dtype.str]))
        digest.update(data.tobytes())
    return digest.hexdigest()


def _state_value_digest(value):
    """SHA-256 по значениям состояния Brian2 в фиксированном представлении."""
    digest = hashlib.sha256()

    def feed(tag, payload=b""):
        digest.update(tag)
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)

    def visit(item, path):
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise TypeError(f"Ключи состояния Brian2 в {path} должны быть строками.")
            feed(b"D", len(item).to_bytes(8, "little"))
            for key in sorted(item):
                feed(b"K", key.encode("utf-8"))
                visit(item[key], f"{path}.{key}")
        elif isinstance(item, (list, tuple)):
            # Порядок важен для слотов очереди спайков и синапсов внутри слота.
            feed(b"L" if isinstance(item, list) else b"T", len(item).to_bytes(8, "little"))
            for index, child in enumerate(item):
                visit(child, f"{path}[{index}]")
        elif isinstance(item, np.ndarray):
            if item.dtype.kind not in "biufc":
                raise TypeError(f"Неподдерживаемый тип массива состояния в {path}: {item.dtype}.")
            # Сравниваем значения массива, не раскладку в памяти и не общие ссылки.
            dtype = item.dtype.newbyteorder("<")
            feed(b"A", dtype.str.encode("ascii"))
            visit(item.shape, f"{path}.shape")
            feed(b"V", item.astype(dtype, order="C", copy=False).tobytes(order="C"))
        elif item is None:
            feed(b"N")
        elif isinstance(item, (bool, np.bool_)):
            feed(b"B", b"\x01" if item else b"\x00")
        elif isinstance(item, (int, np.integer)):
            feed(b"I", str(int(item)).encode("ascii"))
        elif isinstance(item, (float, np.floating)):
            feed(b"F", struct.pack("<d", float(item)))
        elif isinstance(item, str):
            feed(b"S", item.encode("utf-8"))
        else:
            raise TypeError(f"Неподдерживаемый тип состояния в {path}: {type(item).__name__}.")

    visit(value, "network")
    return digest.hexdigest()


def _full_state_digest(model):
    # Brian2 включает в снимок часы, время сети, очереди, мониторы и
    # динамические переменные. Генератор случайных чисел сохраняется отдельно.
    return _state_value_digest(model.network._full_state())


def _synaptic_weights_digest(model):
    return _array_digest(*(syn.w[:] for syn in (*model.s1, model.s2, model.s3)))


def _train_clean(model, run):
    # Отдельный seed для пуассоновского кодирования после инициализации сети.
    b2.seed(int(run["train_seed"]))
    model.train(clean_rates(run["train_pixels"]), run["train_labels"])


# Ячейка 16
def _verify_zero_noise(pixels, clean, noise_types, noise_space):
    zero_field = np.zeros_like(pixels, dtype=np.float64)
    for noise_type in noise_types:
        zero_pixels = noisy_pixels(pixels, noise_type, 0.0, zero_field, noise_space=noise_space)
        if not np.array_equal(clean_rates(zero_pixels), clean):
            raise RuntimeError(f"Кодирование при σ=0 отличается от исходного для {noise_type}.")


def _noise_realization(noise_seed, repeat, shape):
    # Отдельный поток PCG64 для каждого повтора. Расширение серии
    # не меняет ни seed, ни поле повторов с прежними номерами.
    sequence = np.random.SeedSequence([int(noise_seed), int(repeat)])
    seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
    generator = np.random.Generator(np.random.PCG64(seed))
    return seed, generator.standard_normal(shape, dtype=np.float64)


def _validated_evaluation_metrics(metrics, labels, classes):
    """Проверяем содержимое результата до записи и после чтения."""
    matrix = np.asarray(metrics["cm"])
    num_classes = len(classes)
    counts = np.asarray([np.count_nonzero(labels == label) for label in classes])
    if (
        matrix.shape != (num_classes, num_classes)
        or matrix.dtype.kind not in "iu"
        or np.any(matrix < 0)
        or not np.array_equal(matrix.sum(axis=1), counts)
        or counts.sum() != len(labels)
        or np.any(counts == 0)
    ):
        raise ValueError("Матрица ошибок несовместима с классами и тестовыми метками.")

    correct_by_class = [int(value) for value in np.diag(matrix)]
    if not np.array_equal(metrics["correct_by_class"], correct_by_class):
        raise ValueError("Показатели по классам несовместимы с матрицей ошибок.")
    accuracy = float(metrics["accuracy"])
    ties_pct = float(metrics["ties_pct"])
    silence_pct = float(metrics["silence_pct"])
    test_seconds = float(metrics["test_seconds"])
    if (
        accuracy != sum(correct_by_class) / len(labels)
        or not 0 <= silence_pct <= ties_pct <= 100
        or not np.isfinite(test_seconds)
        or test_seconds < 0
    ):
        raise ValueError("Точность, доли ничьих и молчания или длительность теста повреждены.")

    return {
        "accuracy": accuracy,
        "ties_pct": ties_pct,
        "silence_pct": silence_pct,
        "correct_by_class": correct_by_class,
        "correct": sum(correct_by_class),
        "incorrect": len(labels) - sum(correct_by_class),
        "cm": matrix,
        "test_seconds": test_seconds,
    }
