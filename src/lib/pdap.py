import numpy as np
import logging
import time
from typing import Callable
from lib.ssn import SSN
from lib.measure import Measure

logging.basicConfig(
    level=logging.DEBUG,
)


class PDAP:
    def __init__(
        self,
        K_transpose: np.ndarray,
        target: np.ndarray,
        alpha: float,
        M: float = 1e6,
        ssn_steps: int = 100,
    ) -> None:
        self.K_norms = np.linalg.norm(K_transpose, axis=1)
        self.K_norms[self.K_norms == 0] = 1  # Avoid division by zero
        self.K_transpose = np.divide(K_transpose, self.K_norms.reshape(-1, 1))
        self.target_norm = np.linalg.norm(target)
        self.target = target / self.target_norm
        self.norm_K = np.max(np.linalg.norm(self.K_transpose, axis=1))
        self.alpha = alpha
        self.residuum = (
            lambda u, c: u.duality_pairing(self.K_transpose) + c - self.target
        )
        self.g = lambda u: self.alpha * np.linalg.norm(u, ord=1)
        self.j = lambda u, c: float(
            0.5 * np.linalg.norm(self.residuum(u, c)) ** 2 + self.g(u.coefficients)
        )
        self.u_0 = Measure()
        self.c_0 = 0
        self.M_0 = float(
            min(M, self.j(self.u_0, self.c_0) / self.alpha)
        )  # Bound on the norm of iterates
        self.M = self.M_0
        self.machine_precision = 1e-12
        self.ssn_steps = ssn_steps
        self.C = 4 * self.M**2 * self.norm_K**2  # Smoothness constant

    def reinitialize(self):
        # Reinitialize the object for a new value of alpha
        self.g = lambda u: self.alpha * np.linalg.norm(u, ord=1)
        self.j = lambda u, c: float(
            0.5 * np.linalg.norm(self.residuum(u, c)) ** 2 + self.g(u.coefficients)
        )
        self.M_0 = float(min(self.M_0, self.j(self.u_0, self.c_0) / self.alpha))
        self.M = self.M_0
        self.C = 4 * self.M**2 * self.norm_K**2  # Smoothness constant

    def finite_dimensional_step(
        self,
        u: Measure,
        c: float,
        Psi: float,
    ) -> tuple:
        K_support = np.ones(len(self.target)).reshape(-1, 1)
        coefs = np.array([c])
        if len(u.coefficients):
            measure_K = self.K_transpose[u.support.flatten()].T
            K_support = np.hstack((measure_K, K_support))
            coefs = np.hstack((u.coefficients, coefs))
        u_0 = coefs.copy()
        ssn = SSN(
            K=K_support,
            alpha=self.alpha,
            target=self.target,
            M=self.M,
            maximum_iterations=self.ssn_steps,
        )
        ssn_solution = ssn.solve(tol=Psi, u_0=u_0)
        u_raw = ssn_solution[:-1]
        c_plus = ssn_solution[-1]
        # Reconstruct u
        if len(u_raw):
            u_plus = Measure(
                support=u.support[u_raw != 0].copy(),
                coefficients=u_raw[u_raw != 0].copy(),
            )
        else:
            u_plus = Measure()
        tuples = [
            (u_plus, c_plus),
            (u, c),
        ]
        values = [self.j(u, c) for u, c in tuples]
        best_value = np.argmin(values)
        u_plus, c_plus = tuples[best_value]
        return u_plus, c_plus

    def Phi(self, p_u: np.ndarray, u: Measure, x: int, c: float) -> float:
        return (
            self.M * (max(0, np.abs(p_u[x]) - self.alpha))
            + self.g(u.coefficients)
            - u.duality_pairing(p_u)
        )

    def solve(
        self,
        tol: float,
        u_0: Measure = Measure(),
        c_0: float = 0,
    ) -> tuple:
        self.M = min(self.M_0, float(self.j(u_0, c_0) / self.alpha))
        k = 0
        t_0 = time.perf_counter()
        u = u_0.copy()
        c = c_0
        residuum_u = self.residuum(u, c)
        p_u = -self.K_transpose @ residuum_u
        x = np.argmax(np.abs(p_u))
        Phi_value = self.Phi(p_u, u, x, c)
        while Phi_value > tol:
            eta = max(
                min(1 - 10 * self.machine_precision, Phi_value / self.C),
                10 * self.machine_precision,
            )
            v_k = Measure(support=[[x]], coefficients=[self.M * np.sign(p_u[x])])
            u_plus = u * (1 - eta) + v_k * eta
            logging.info(f"Computing SSN in {len(u_plus.support)+1} dimensions")
            u, c = self.finite_dimensional_step(
                u_plus,
                c,
                self.machine_precision,
            )
            self.M = float(self.j(u, c) / self.alpha)
            residuum_u = self.residuum(u, c)
            p_u = -self.K_transpose @ residuum_u
            x = np.argmax(np.abs(p_u))
            Phi_value = self.Phi(p_u, u, x, c)
            logging.info(
                f"{k}: Phi {Phi_value:.3E}, c {c:.3E}, support {len(u.support)}"
            )
            k += 1
        u, c = self.finite_dimensional_step(
            u,
            c,
            self.machine_precision,
        )
        logging.info(
            f"LGCG converged in {k} iterations to tolerance {tol:.3E} with final sparsity of {len(u.support)}"
        )
        # Rescale the solution
        for ind, x in enumerate(u.support):
            u.coefficients[ind] /= self.K_norms[x[0]]
        u = u * self.target_norm
        c = c * self.target_norm
        total_time = time.perf_counter() - t_0
        return u, c, total_time
