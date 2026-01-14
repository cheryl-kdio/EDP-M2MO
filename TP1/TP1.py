# \begin{center}
# \textbf{Finite Difference Methods for European Options}
# 
# \vspace{0.1cm}
# 
# \hrule
# \vspace{0.2cm}
# 
# \textbf{Binôme 1 :} KOUADIO Cheryl\\
# \textbf{Binôme 2 :} KOUGOUM Marilene \\[0.2cm]
# 
# Université Paris Cité \\
# Master 2 Modélisation Aléatoire et Finance Quantitative (M2MO) \\[0.2cm]
# 
# \textbf{Année académique :} 2025--2026

# %%
# Package imports

import numpy as np
import matplotlib.pyplot as plt
import numpy.linalg as lng
from scipy.sparse import diags,eye
from abc import ABC, abstractmethod
import scipy.stats as stats
from scipy.sparse import csr_matrix as sparse
from scipy.sparse.linalg import spsolve
import pandas as pd
import time
from pprint import pprint

# %%
class SchemeBase(ABC):
    """
    Classe de base pour les schémas numériques de l'équation de Black-Scholes.
    """
    def __init__(self, r, sigma, K, T, N, J, Smin, Smax):
        # Financial parameters
        self.r = r
        self.sigma = sigma
        self.K = K
        self.T = T

        # Numerical parameters
        self.N = N
        self.J = J
        self.Smin = Smin
        self.Smax = Smax

        # Grids
        self.dt = T / N
        self.h = (Smax - Smin) / (J + 1)
        self.s = Smin + self.h * np.arange(1, J + 1)

        # Operator
        self.A, self.alpha, self.beta = self._build_matrix_A()

    def phi(self, s):
        """
        Condition initiale (payoff) pour un put européen.
        𝜙(s) = max(K - s, 0)
        """
        return np.maximum(self.K - s, 0)

    def uleft(self, t):
        """
        Condition aux limites à gauche pour un put européen.
        u( t, Smin ) = K * exp(-r * t) - S
        """
        return self.K * np.exp(-self.r * t) - self.Smin

    def uright(self, t):
        """
        Condition aux limites à droite pour un put européen.
        u( t, Smax ) = 0
        """
        return 0.0

    def _build_matrix_A(self):
        """
        Matrice d'amplification A.
        """
        alpha = 0.5 * self.sigma**2 * (self.s**2 / self.h**2)
        beta  = self.r * self.s / (2 * self.h)

        lower = -alpha[1:] + beta[1:]        # sous-diagonale
        main  = 2 * alpha + self.r            # diagonale principale
        upper = -alpha[:-1] - beta[:-1]       # sur-diagonale

        A = diags(
            diagonals=[lower, main, upper],
            offsets=[-1, 0, 1],
            shape=(self.J, self.J),
            format="csr"
        )

        return A, alpha, beta


    def q(self, t):
        """
        Vecteur des conditions aux limites.
        """
        y = np.zeros(self.J)
        y[0]  = (-self.alpha[0] + self.beta[0]) * self.uleft(t)
        y[-1] = (-self.alpha[-1] - self.beta[-1]) * self.uright(t)
        return y

    def interpolate(self, Sval, U):
        """
        Interpolation linéaire pour obtenir la valeur approximée d'un put
        en un point spot Sval donné.
        """
        if Sval <= self.Smin:
            return self.uleft(self.T)
        elif Sval >= self.Smax:
            return self.uright(self.T)
        else:
            return np.interp(Sval, self.s, U)

    # Abstract method
    @abstractmethod
    def solve(self):
        """
        Méthode abstraite de résolution du schéma numérique.
        """
        raise NotImplementedError("Méthode solve() à implémenter dans la classe fille")

# %%
class SchemeEE(SchemeBase):
    """
    Schéma d'Euler explicite.
    """
    def __init__(self, r, sigma, K, T, N, J, Smin, Smax):
        super().__init__(r, sigma, K, T, N, J, Smin, Smax)
        self.scheme_name = "Euler Explicite"

    def solve(self):
        """
        Résolution du schéma d'Euler explicite.
        """
        U = self.phi(self.s)

        for n in range(self.N):
            t = n * self.dt
            U = U - self.dt * (self.A @ U + self.q(t))

        return U,t

# %%
class SchemeEI(SchemeBase):
    """
    Schéma d'Euler implicite.
    """
    def __init__(self, r, sigma, K, T, N, J, Smin, Smax):
        super().__init__(r, sigma, K, T, N, J, Smin, Smax)
        self.scheme_name = "Euler Implicite"

    def solve(self):
        U = self.phi(self.s)
        I = eye(self.J, format="csr")

        for n in range(self.N):
            t = n * self.dt
            U = spsolve(I + self.dt * self.A, U - self.dt * self.q(t))

        return U,t

# %%
class SchemeCN(SchemeBase):
    """
    Schéma de Crank-Nicolson.
    """
    def __init__(self, r, sigma, K, T, N, J, Smin, Smax):
        super().__init__(r, sigma, K, T, N, J, Smin, Smax)
        self.scheme_name = "Crank-Nicolson"

    def solve(self):
        U = self.phi(self.s)
        I = eye(self.J, format="csr")
        factor_minus = I - 0.5 * self.dt * self.A
        factor_plus = I + 0.5 * self.dt * self.A

        for n in range(self.N):
            t = n * self.dt
            U = spsolve(factor_plus, factor_minus@U - self.dt * self.q(t))
        return U,t

# %% [markdown]
# # Résultats des schémas numériques

# %%
r_ = 0.1
sigma_ = 0.2
K_ = 100
T_ = 1
Smin_ = 0
Smax_ = 200
print("Paramètres financiers:")
print("r=%.2f" %r_, "sigma=%.2f" %sigma_, "K=%.0f" %K_, "T=%.0f" %T_)

# Definition des paramètres dans un dictionnaire
params = dict(
    r=r_,
    sigma=sigma_,
    K=K_,
    T=T_,
    N=None, # Valeur à définir plus tard
    J=None, # Valeur à définir plus tard
    Smin=Smin_,
    Smax=Smax_
)

# %% [markdown]
# ## Résultat du schéma d'Euler explicite

# %%
# Cas 1 : N = 10, J varie dans `values`

values = [10, 20, 50]
N_fixed = 10

cfl_records1 = []

fig, axes = plt.subplots(1, 3, figsize=(24, 8), sharey=False)
for j, J_ in enumerate(values):
    params['N'] = N_fixed
    params['J'] = J_

    ee = SchemeEE(**params)
    U, t = ee.solve()
    s = ee.s
    dt = ee.dt

    #CFL condition
    CFL = dt / (ee.h ** 2) * (ee.sigma ** 2) * (ee.Smax ** 2)

    # Enregistrement dans la table
    cfl_records1.append({
        "N": N_fixed,
        "J": J_,
        "CFL": CFL
    })

    ax = axes[j]
    ax.plot(s, U, label="Prix option")
    ax.plot(s, ee.phi(s), 'k--', label="Payoff")

    ax.set_title(f"N = {N_fixed}, J = {J_}")
    ax.set_xlabel("s")
    if j == 0:
        ax.set_ylabel("u(t,s)")
    ax.legend()

plt.suptitle(
    f"Evolution du prix du put européen -- Scheme {ee.scheme_name}, N fixé à {N_fixed}",
    fontsize=16
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()


# %%

# Cas 2 : N = J avec N, J dans `values`
values = [10, 20, 50]
cfl_records2 = []

fig, axes = plt.subplots(1, 3, figsize=(24, 8), sharey=False)
for j, N_ in enumerate(values):
    params['N'] = N_
    params['J'] = N_

    ee = SchemeEE(**params)
    U, t = ee.solve()
    s = ee.s
    dt = ee.dt

    #CFL condition
    CFL = dt / (ee.h ** 2) * (ee.sigma ** 2) * (ee.Smax ** 2)

    cfl_records2.append({
        "N": N_,
        "J": N_,
        "CFL": CFL
    })

    ax = axes[j]
    ax.plot(s, U, label="Prix option")
    ax.plot(s, ee.phi(s), 'k--', label="Payoff")

    ax.set_title(f"N = J = {N_}, CFL={CFL:.2f}")
    ax.set_xlabel("s")
    if j == 0:
        ax.set_ylabel("u(t,s)")
    ax.legend()

plt.suptitle(
    f"Evolution du prix du put européen -- Scheme {ee.scheme_name}, N = J",
    fontsize=16
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()


# %%
# CFL CONDITIONS
cfl_df1 = pd.DataFrame(cfl_records1)  # Cas 1 : N fixé
cfl_df2 = pd.DataFrame(cfl_records2)  # Cas 2 : N = J

cfl_df1 = cfl_df1.rename(columns={"CFL": "CFL (N=10)"})
cfl_df2 = cfl_df2.rename(columns={"CFL": "CFL (N=J)"})

cfl_table = pd.merge(
    cfl_df1[["J", "CFL (N=10)"]],
    cfl_df2[["J", "CFL (N=J)"]],
    on="J",
    how="inner"
)

cfl_table


# %% [markdown]
# Origine des oscillations
# %%
# Paramètres
params['N'] = 10
params['J'] = 50

ee = SchemeEE(**params)
ee.solve()

# Matrice d'amplification
A = ee.A.toarray()
B = np.eye(ee.J) - ee.dt * A

# Valeurs propres
eigenvalues = lng.eigvals(B)
spectral_radius = np.max(np.abs(eigenvalues))
norm_B = lng.norm(B, 2)

# Tableau récapitulatif
df_spectrum = pd.DataFrame({
    "Valeur propre": eigenvalues,
    "|Valeur propre|": np.abs(eigenvalues)
}).sort_values("|Valeur propre|", ascending=False)

# Affichage
print("=== Analyse de stabilité du schéma explicite ===\n")

print("Paramètres numériques :")
print(f"  N = {ee.N},  J = {ee.J},  dt = {ee.dt:.2f},  h  = {ee.h:.2f}\n")

print("10 plus grandes valeurs propres de B (triées par module décroissant) :")
print(df_spectrum.head(10).to_string(index=False))

print("Norme matricielle induite (norme 2) :")
print(f"  ||B||₂ = {norm_B:.6f}\n")



# %% [markdown]
# ## Résultat du schéma d'Euler implicite et de Crank-Nicolson

# ### Cas du schéma d'Euler implicite

# %%
params['J'] = 50
params['N'] = 10

print("Paramètres financiers:")
print("r=%.2f" %r_, "sigma=%.2f" %sigma_, "K=%.0f" %K_, "T=%.0f" %T_)

print("Paramètres numériques:")
print("J=%.0f" %params['J'], "N=%.0f" %params['N'])

# %%
ei = SchemeEI(**params)
U,t = ei.solve()
s = ei.s
dt = ei.dt

plt.figure(figsize=(6, 6))
plt.plot(s,U,label="t=%.2f" %(t+dt))
plt.plot(s,ei.phi(s), 'k--', label="payoff")
plt.xlabel("s")
plt.ylabel("u(t,s)")
plt.title("Evolution du prix du put européen au cours du temps [Euler Implicite]")
plt.legend()
plt.show()

# %% [markdown]
# ### Cas du schéma de Crank-Nicolson

# %%
params['J'] = 50
params['N'] = 10

print("Paramètres financiers:")
print("r=%.2f" %r_, "sigma=%.2f" %sigma_, "K=%.0f" %K_, "T=%.0f" %T_)

print("Paramètres numériques:")
print("J=%.0f" %params['J'], "N=%.0f" %params['N'])

# %%
cn = SchemeCN(**params)
U,t = cn.solve()
s = cn.s
dt = cn.dt

plt.figure(figsize=(6, 6))
plt.plot(s,U,label="t=%.2f" %(t+dt))
plt.plot(s,cn.phi(s), 'k--', label="payoff")
plt.xlabel("s")
plt.ylabel("u(t,s)")
plt.title("Evolution du prix du put européen au cours du temps [Crank-Nicolson]")
plt.legend()
plt.show()

# # Complément 1: Black and Scholes
# %%
print("Paramètres financiers:")
Sval = 80
print("r=%.2f" %r_, "sigma=%.2f" %sigma_, "K=%.0f" %K_, "T=%.0f" %T_, "Sval=%.2f" %Sval)

# %%
# Implementation de la formule de Black and Scholes
def dplus(x,K,r,sigma,T,t):
    tau = T-t
    numerator = np.log(x/K) + tau * (r + 0.5*sigma**2)
    denominator = sigma * np.sqrt(tau)
    return numerator / denominator

def dmoins(dplus_,sigma,tau):
    return dplus_ - sigma * np.sqrt(tau)

def compute_BS_price(x,K,r,sigma,T,t=0,type_='call'):
    tau = T-t
    dplus_ = dplus(x,K,r,sigma,T,t)
    dmoins_ = dmoins(dplus_,sigma,tau)
    if type_ == 'call':
        return x*stats.norm.cdf(dplus_) - K * np.exp(-r*tau) * stats.norm.cdf(dmoins_)
    elif type_=='put':
        return K* np.exp(-r*tau)* stats.norm.cdf(-dmoins_) - x * stats.norm.cdf(-dplus_)

# %%
price_BS = compute_BS_price(Sval, params['K'], params['r'], params['sigma'], params['T'], t=0, type_='put')
print("Prix théorique du put pour S=%.2f : %.4f" %(Sval, price_BS))

# %%
def get_convergence_table(N_grid, J_grid, params, Sval, scheme_class):

    est_prices = []
    errex = []
    errors = []
    cpu_times = []

    # Prix exact (identique pour tous)
    BS_price = compute_BS_price(
        Sval, params['K'], params['r'],
        params['sigma'], params['T'],
        t=0, type_='put'
    )

    for N, J in zip(N_grid, J_grid):
        params['N'] = N
        params['J'] = J

        start = time.time()
        scheme = scheme_class(**params)
        U, _ = scheme.solve()
        tcpu = time.time() - start

        price_est = scheme.interpolate(Sval, U)

        est_prices.append(price_est)
        errex.append(abs(price_est - BS_price))
        cpu_times.append(tcpu)

    est_prices = np.array(est_prices)
    errors = np.zeros(len(est_prices))
    errors[1:] = np.abs(np.diff(est_prices))
    errex = np.array(errex)
    cpu_times = np.array(cpu_times)

    # Ordre de convergence global
    alpha = np.zeros(len(errors))
    h_step = (params["Smax"] - params["Smin"]) / (J_grid + 1)
    alpha[1:] = np.log(errex[:-1] / errex[1:]) / np.log(h_step[:-1] / h_step[1:])

    df = pd.DataFrame({
        "J": J_grid,
        "N": N_grid,
        "U(s)": est_prices,
        "error": errors,
        "alpha": alpha,
        "errex": errex,
        "tcpu": cpu_times
    })

    return df.round(6)


# %% [markdown]
# ## Résultats

# %%
N_grid = J_grid = np.array([10, 20, 40, 80, 160])
print("Cas N = J\n", "="*75)

print("Convergence Table for Scheme EE:")
print(get_convergence_table(N_grid, J_grid, params, Sval, SchemeEE))

print("="*75, "\nConvergence Table for Scheme EI:")
print(get_convergence_table(N_grid, J_grid, params, Sval, SchemeEI))

print("="*75, "\nConvergence Table for Scheme CN:")
print(get_convergence_table(N_grid, J_grid, params, Sval, SchemeCN))

# %% [markdown]

# %%
N_grid = np.array([(j**2)/10 for j in J_grid]).astype(int)

print("Cas N = J^2/10\n", "="*75)
print("Convergence Table for Scheme EE:")
print(get_convergence_table(N_grid, J_grid, params, Sval, SchemeEE))

print("="*75, "\nConvergence Table for Scheme EI:")
print(get_convergence_table(N_grid, J_grid, params, Sval, SchemeEI))

print("="*75, "\nConvergence Table for Scheme CN:")
print(get_convergence_table(N_grid, J_grid, params, Sval, SchemeCN))


# %%
N_grid = np.array([(j)/10 for j in J_grid]).astype(int)

print("Cas N = J^2/10\n", "="*75)
print("Convergence Table for Scheme EE:")
print(get_convergence_table(N_grid, J_grid, params, Sval, SchemeEE))

print("="*75, "\nConvergence Table for Scheme EI:")
print(get_convergence_table(N_grid, J_grid, params, Sval, SchemeEI))

print("="*75, "\nConvergence Table for Scheme CN:")
print(get_convergence_table(N_grid, J_grid, params, Sval, SchemeCN))


# %% [markdown]
# # Complément 2 : Call option

# ## Implémentations

# %%
class SchemeBase(ABC):
    """
    Classe de base pour les schémas numériques de l'équation de Black-Scholes.
    """
    def __init__(self, r, sigma, K, T, N, J, Smin, Smax):
        # Financial parameters
        self.r = r
        self.sigma = sigma
        self.K = K
        self.T = T

        # Numerical parameters
        self.N = N
        self.J = J
        self.Smin = Smin
        self.Smax = Smax

        # Grids
        self.dt = T / N
        self.h = (Smax - Smin) / (J + 1)
        self.s = Smin + self.h * np.arange(1, J + 1)

        # Operator
        self.A, self.alpha, self.beta = self._build_matrix_A()

    def phi(self, s):
        """
        Condition initiale (payoff) pour un call européen.
        𝜙(s) = max(s - K, 0)
        """
        return np.maximum(s-self.K, 0)

    def uleft(self, t):
        """
        Condition aux limites à gauche pour un call européen.
        """
        return 0.0

    def uright(self, t):
        """
        Condition aux limites à droite pour un put européen.
        """
        return self.Smax - self.K * np.exp(-self.r * t)

    def _build_matrix_A(self):
        """
        Matrice d'amplification A.
        """
        alpha = 0.5 * self.sigma**2 * (self.s**2 / self.h**2)
        beta  = self.r * self.s / (2 * self.h)

        lower = -alpha[1:] + beta[1:]        # sous-diagonale
        main  = 2 * alpha + self.r            # diagonale principale
        upper = -alpha[:-1] - beta[:-1]       # sur-diagonale

        A = diags(
            diagonals=[lower, main, upper],
            offsets=[-1, 0, 1],
            shape=(self.J, self.J),
            format="csr"
        )

        return A, alpha, beta

    def q(self, t):
        """
        Vecteur des conditions aux limites.
        """
        y = np.zeros(self.J)
        y[0]  = (-self.alpha[0] + self.beta[0]) * self.uleft(t)
        y[-1] = (-self.alpha[-1] - self.beta[-1]) * self.uright(t)
        return y

    def interpolate(self, Sval, U):
        """
        Interpolation linéaire pour obtenir la valeur approximée d'un put
        en un point spot Sval donné.
        """
        if Sval <= self.Smin:
            return self.uleft(self.T)
        elif Sval >= self.Smax:
            return self.uright(self.T)
        else:
            return np.interp(Sval, self.s, U)

    # Abstract method
    @abstractmethod
    def solve(self):
        """
        Méthode abstraite de résolution du schéma numérique.
        """
        raise NotImplementedError("Méthode solve() à implémenter dans la classe fille")

# %%
class SchemeEE(SchemeBase):
    """
    Schéma d'Euler explicite.
    """
    def __init__(self, r, sigma, K, T, N, J, Smin, Smax):
        super().__init__(r, sigma, K, T, N, J, Smin, Smax)
        self.scheme_name = "Euler Explicite"

    def solve(self):
        """
        Résolution du schéma d'Euler explicite.
        """
        U = self.phi(self.s)

        for n in range(self.N):
            t = n * self.dt
            U = U - self.dt * (self.A @ U + self.q(t))

        return U,t

# %%
class SchemeEI(SchemeBase):
    """
    Schéma d'Euler implicite.
    """
    def __init__(self, r, sigma, K, T, N, J, Smin, Smax):
        super().__init__(r, sigma, K, T, N, J, Smin, Smax)
        self.scheme_name = "Euler Implicite"

    def solve(self):
        U = self.phi(self.s)
        I = eye(self.J, format="csr")

        for n in range(self.N):
            t = n * self.dt
            U = spsolve(I + self.dt * self.A, U - self.dt * self.q(t))

        return U,t

# %%
class SchemeCN(SchemeBase):
    """
    Schéma de Crank-Nicolson.
    """
    def __init__(self, r, sigma, K, T, N, J, Smin, Smax):
        super().__init__(r, sigma, K, T, N, J, Smin, Smax)
        self.scheme_name = "Crank-Nicolson"

    def solve(self):
        U = self.phi(self.s)
        I = eye(self.J, format="csr")
        factor_minus = I - 0.5 * self.dt * self.A
        factor_plus = I + 0.5 * self.dt * self.A

        for n in range(self.N):
            t = n * self.dt

            U = spsolve(factor_plus, factor_minus@U - self.dt * self.q(t))
        return U,t

# %% [markdown]
# ## Résultats des schémas numériques

# %% [markdown]
# ### Cas du schéma d'Euler explicite

# %%
# Cas 1 : N = 10, J varie dans `values` pour le call européen
values = [10, 20, 50]
N_fixed = 10
cfl_records1 = []

fig, axes = plt.subplots(1, 3, figsize=(24, 8), sharey=False)
for j, J_ in enumerate(values):
    params['N'] = N_fixed
    params['J'] = J_

    ee = SchemeEE(**params)
    U, t = ee.solve()
    s = ee.s
    dt = ee.dt

    # Condition CFL
    CFL = dt / (ee.h ** 2) * (ee.sigma ** 2) * (ee.Smax ** 2)

    # Enregistrement
    cfl_records1.append({
        "N": N_fixed,
        "J": J_,
        "CFL": CFL
    })

    ax = axes[j]
    ax.plot(s, U, label="Prix option")
    ax.plot(s, ee.phi(s), 'k--', label="Payoff")

    ax.set_title(f"N = {N_fixed}, J = {J_}, CFL={CFL:.2f}")
    ax.set_xlabel("s")
    if j == 0:
        ax.set_ylabel("u(t,s)")
    ax.legend()

plt.suptitle(
    f"Evolution du prix du call européen -- Scheme {ee.scheme_name}, N fixé à {N_fixed}",
    fontsize=16
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()


# %%
#Cas 2 : N = J avec N, J dans `values` pour le call européen
cfl_records2 = []

fig, axes = plt.subplots(1, 3, figsize=(24, 8), sharey=False)
for j, N_ in enumerate(values):
    params['N'] = N_
    params['J'] = N_

    ee = SchemeEE(**params)
    U, t = ee.solve()
    s = ee.s
    dt = ee.dt

    # Condition CFL
    CFL = dt / (ee.h ** 2) * (ee.sigma ** 2) * (ee.Smax ** 2)

    cfl_records2.append({
        "N": N_,
        "J": N_,
        "CFL": CFL
    })

    ax = axes[j]
    ax.plot(s, U, label="Prix option")
    ax.plot(s, ee.phi(s), 'k--', label="Payoff")

    ax.set_title(f"N = J = {N_}, CFL={CFL:.2f}")
    ax.set_xlabel("s")
    if j == 0:
        ax.set_ylabel("u(t,s)")
    ax.legend()

plt.suptitle(
    f"Evolution du prix du call européen -- Scheme {ee.scheme_name}, N = J",
    fontsize=16
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# ### Cas des schémas d'Euler implicite et de Crank-Nicolson

# %%
params['J'] = 50
params['N'] = 10

print("Paramètres financiers:")
print("r=%.2f" %r_, "sigma=%.2f" %sigma_, "K=%.0f" %K_, "T=%.0f" %T_)

print("Paramètres numériques:")
print("J=%.0f" %params['J'], "N=%.0f" %params['N'])

# %%
ei = SchemeEI(**params)
U,t = ei.solve()
s = ei.s
dt = ei.dt

plt.figure(figsize=(6, 6))
plt.plot(s,U,label="t=%.2f" %(t+dt))
plt.plot(s,ei.phi(s), 'k--', label="payoff")
plt.xlabel("s")
plt.ylabel("u(t,s)")
plt.title("Evolution du prix du call européen au cours du temps [Euler Implicite]")
plt.legend()
plt.show()

# %%
cn = SchemeCN(**params)
U,t = cn.solve()
s = cn.s
dt = cn.dt

plt.figure(figsize=(6, 6))
plt.plot(s,U,label="t=%.2f" %(t+dt))
plt.plot(s,cn.phi(s), 'k--', label="payoff")
plt.xlabel("s")
plt.ylabel("u(t,s)")
plt.title("Evolution du prix du call européen au cours du temps [Crank-Nicolson]")
plt.legend()
plt.show()


