"""RGB-слой. Единственные функциональные замены в классе — размер входа и обнуление в паузе."""
from snn_parallel.antonov import (b2, np, tqdm, confusion_matrix, NEURONS_PER_CLASS,
                                  PRESENT_MS, REST_MS, DT_MS)

class RGBModel:

    def __init__(self, classes, seed):

        b2.start_scope()
        b2.defaultclock.dt = DT_MS * b2.ms
        b2.seed(int(seed))

        self.classes = list(classes)
        self.n_e = len(classes) * NEURONS_PER_CLASS

        # Входной слой: 3072 пуассоновских нейрона.
        self.poisson = b2.PoissonGroup(
            3072,
            rates=np.zeros(3072) * b2.Hz,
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
            np.zeros(3072)*b2.Hz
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
