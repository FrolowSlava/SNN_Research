"""Меняются только множители при следах. Состояние, пауза и оценка наследуются от B."""
import numpy as np
from hog_model import AdaptedModel
from plasticity_plan import FACTORS
from snn_parallel.contracts import require


class PlasticityModel(AdaptedModel):
    def __init__(self, classes, seed, variant):
        self.variant = variant
        self.coefficients = FACTORS[variant]
        super().__init__(classes, seed, "B")

    def train(self, images, labels):
        self.learning = True
        try:
            for image, label in zip(images, labels, strict=True):
                self.e.v2 = "vt"
                target = self.classes.index(int(label))
                for j, syn in enumerate(self.s1):
                    pre, post = self.coefficients[int(j != target)]
                    syn.lr1 = pre
                    syn.lr2 = post
                    require(np.all(syn.lr1[:] == pre) and np.all(syn.lr2[:] == post),
                            "Коэффициенты S1")
                self.present(image)
        finally:
            self.learning = False
