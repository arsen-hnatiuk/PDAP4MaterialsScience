# An implementation of the semismooth Newton method following Section 3 of https://mediatum.ub.tum.de/doc/1241413/1241413.pdf

import numpy as np
import logging

logging.basicConfig(
    level=logging.DEBUG,
)


class SSN:
    def __init__(
        self,
        K: np.ndarray,
        alpha: float,
        target: np.ndarray,
        M: float,
        maximum_iterations: int = 1000,
        regularization: str = "mixed",
    ) -> None:
        self.K = K
        if all(self.K.shape):
            self.target = target
            self.alpha = alpha
            self.p = lambda u: -np.array(self.K.T @ (self.K @ u - self.target))  # -f'
            self.hessian = lambda u: np.array(self.K.T @ self.K)
            self.M = M
            self.maximum_iterations = maximum_iterations
            self.regularization = regularization
            if regularization == "mixed":
                self.g = lambda u: self.alpha * np.linalg.norm(u[:-1], ord=1)
            else:
                self.g = lambda u: self.alpha * np.linalg.norm(u, ord=1)
            self.j = lambda u: float(
                0.5 * np.linalg.norm(self.K @ u - self.target) ** 2 + self.g(u)
            )

    def Psi(self, u: np.ndarray) -> np.ndarray:
        u = u.copy()
        p = self.p(u)
        constant_part = -np.matmul(p, u) + self.g(u)
        constant_variable_part = self.M * np.abs(p[-1])
        if len(p) > 1:
            variable_variable_part = self.M * max(
                0, np.max(np.abs(p[:-1]) - self.alpha)
            )
        else:
            variable_variable_part = 0
        variable_part = max(constant_variable_part, variable_variable_part)
        return max(variable_part, abs(constant_part))

    def prox(self, q: np.ndarray) -> np.ndarray:
        q = q.copy()
        to_return = np.zeros(q.shape)
        for i, val in enumerate(q):
            if np.abs(val) > self.alpha:
                to_return[i] = val - self.alpha * np.sign(val)
        if self.regularization == "mixed":
            to_return[-1] = q[-1]  # Last element is not regularized
        return to_return

    def grad_prox(self, q: np.ndarray) -> np.ndarray:
        q = q.copy()
        if self.regularization == "mixed":
            q[-1] = self.alpha + 1  # Last element is not regularized
        return np.diag(np.where(np.abs(q) > self.alpha, 1, 0))

    def solve(self, tol: float, u_0: np.ndarray) -> np.ndarray:
        # Semismooth Newton method (globalized via line search)
        if not all(self.K.shape):
            logging.debug("Empty input space, retuning u_0")
            return u_0
        theta = tol  # Set initial value for the step length parameter
        Id = np.identity(len(u_0))
        initial_j = self.j(u_0)
        q = u_0  #  + self.p(u_0)
        prox_q = self.prox(q)  # The actual iterate
        psi_val = min(self.Psi(prox_q), self.Psi(q))
        k = 0
        while psi_val > tol:
            if k > self.maximum_iterations:
                logging.info(
                    f"SSN in {len(prox_q)} dimensions and tolerance {tol:.3E}: MAX ITERATIONS REACHED, {psi_val:.3E} achieved"
                )
                if self.j(prox_q) <= initial_j:
                    return prox_q
                else:
                    return u_0
            right_hand = q - prox_q - self.p(prox_q)
            left_hand = Id + (self.hessian(prox_q) - Id) @ self.grad_prox(q)
            theta = theta / 10
            qdiff = tol + 1
            while qdiff >= tol:
                theta = 2 * theta
                try:
                    direction = np.linalg.solve(left_hand + theta * Id, right_hand)
                except np.linalg.LinAlgError:
                    logging.info(
                        f"SSN in {len(prox_q)} dimensions and tolerance {tol:.3E}: LINEAR SYSTEM NOT SOLVABLE, {psi_val:.3E} achieved"
                    )
                    if self.j(prox_q) <= initial_j:
                        return prox_q
                    else:
                        return u_0
                qnew = q - direction
                prox_qnew = self.prox(qnew)
                qdiff = self.j(prox_qnew) - self.j(prox_q)
            q = qnew
            prox_q = prox_qnew
            self.M = float(min(self.M, self.j(prox_q) / self.alpha))
            psi_val = self.Psi(prox_q)
            k += 1

        # logging.info(
        #     f"SSN in {len(prox_q)} dimensions converged in {k} iterations to tolerance {tol:.3E}"
        # )
        if self.j(prox_q) <= initial_j:
            return prox_q
        else:
            return u_0


# if __name__ == "__main__":
#     K = np.array([[-1, 2, 0], [3, 0, 0], [-1, -2, -1]])
#     u = np.array([-1, -1, -1])
#     y = np.array([1, 0, 4])
#     sn = SSN_POSITIVE(K, 1, y, 20)
#     print(sn.solve(1e-12, u))
