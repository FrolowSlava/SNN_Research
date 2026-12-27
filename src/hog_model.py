"""Размер входа задаётся явно. Конструктор и окна предъявления из rgb_model.RGBModel."""
from snn_parallel.antonov import (b2, np, tqdm, confusion_matrix, NEURONS_PER_CLASS,
                                  PRESENT_MS, REST_MS, DT_MS)

from rgb_model import RGBModel
from snn_parallel.contracts import require
from hog_plan import DIM


class AdaptedModel(RGBModel):

    def __init__(self, classes, seed, mode):
        self.mode = mode
        self.history = []
        self.learning = False

        b2.start_scope()
        b2.defaultclock.dt = DT_MS * b2.ms
        b2.seed(int(seed))

        self.classes = list(classes)
        self.n_e = len(classes) * NEURONS_PER_CLASS

        # Входной слой: RGB или HOG, слой пуассоновских нейрона.
        self.poisson = b2.PoissonGroup(
            DIM[mode],
            rates=np.zeros(DIM[mode]) * b2.Hz,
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
    def _stimulate(self, image):
        mode = self.mode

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
            np.zeros(DIM[mode])*b2.Hz
        )

        self.network.run(
            REST_MS*b2.ms,
            namespace={}
        )

        return after - before

    def train(self, images, labels):
        self.learning = True
        try:
            super().train(images, labels)
        finally:
            self.learning = False

    def present(self, image):
        if not self.learning:
            return self._stimulate(image)
        w0 = weights(self)
        drive = direct(w0,image)
        counts = self._stimulate(image)
        w = weights(self)
        delta = w-w0
        row = dict(drive=drive, before_norm=w.sum(1).tolist(),
                   increased=(delta>0).sum(1).tolist(), decreased=(delta<0).sum(1).tolist())
        if self.mode=="C":
            w,row["normalization"] = normalize(w)
            for k,s in enumerate(self.s1):
                s.w[:] = w[10*k+s.j[:],s.i[:]]
            require(np.array_equal(w,weights(self)),"Запись S1")
        row.update(sums=w.sum(1).tolist(),zero=(w==0).sum(1).tolist(),
                   saturated=(w==.05).sum(1).tolist(),sd=w.std(1).tolist())
        self.history.append(row)
        return counts


def direct(w,rates):
    # Ожидаемая сумма приращений ge за стимул при фиксированных весах.
    return (.35*(w*rates).sum(1)).reshape(3,10).mean(1).tolist()


def weights(model):
    w=np.full((30,len(model.poisson)),np.nan)
    for k,s in enumerate(model.s1):
        w[10*k+s.j[:],s.i[:]]=s.w[:]
    require(np.isfinite(w).all() and w.min()>=0 and w.max()<=.05,"Диапазон S1")
    return w


def normalize(w):
    """Исключаем насыщенные компоненты и заново делим остаток между свободными."""
    require(w.shape==(30,324) and np.isfinite(w).all() and w.min()>=0 and w.max()<=.05,"Вход")
    out=np.zeros_like(w,dtype=float)
    audit=[]
    for src,dst in zip(w,out):
        free=src>0
        support=int(free.sum())
        scale=None
        if support<=162:
            dst[free]=.05
        else:
            while True:
                # Масштаб относительно наибольшего веса защищает от малых знаменателей.
                largest=src[free].max()
                rel=src[free]/largest
                factor=(8.1-.05*int((dst==.05).sum()))/rel.sum()
                values=rel*factor
                hot=values>.05
                if not hot.any():
                    dst[free]=values
                    scale=float(factor)/float(largest)
                    if not np.isfinite(scale):
                        scale=None
                    break
                idx=np.flatnonzero(free)[hot]
                dst[idx]=.05
                free[idx]=False
        error=float(dst.sum()-8.1)
        require(abs(dst.sum()-min(8.1,.05*support))<1e-10 and
                np.all(dst[src==0]==0) and dst.min()>=0 and dst.max()<=.05,"Сумма S1")
        audit.append(dict(support=support,feasible=support>=162,error=error,
                          changed=int((dst!=src).sum()),saturated=float((dst==.05).mean()),
                          scale=scale))
    return out,audit
