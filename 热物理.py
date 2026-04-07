"""
热物理离散方程示例：
用给定的 alpha/beta/gamma 系数组装矩阵 A（b 全 0），
并分别用高斯消元和 LU 分解求解 Ax=b。
"""

from __future__ import annotations

import matplotlib.pyplot as plt


def gaussian_elimination(a: list[list[float]], b: list[float], eps: float = 1e-9) -> tuple[str, list[float] | None]:
    """高斯消元（带列主元）求解 Ax=b。"""
    n = len(a)
    if n == 0 or len(b) != n or any(len(row) != n for row in a):
        return ("维度不匹配", None)
    aug = [a[i][:] + [float(b[i])] for i in range(n)]
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(aug[r][k]))
        aug[k], aug[p] = aug[p], aug[k]
        piv = aug[k][k]
        if abs(piv) < eps:
            continue
        for i in range(k + 1, n):
            f = aug[i][k] / piv
            if abs(f) < eps:
                continue
            for j in range(k, n + 1):
                aug[i][j] -= f * aug[k][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        rhs = aug[i][n] - sum(aug[i][j] * x[j] for j in range(i + 1, n))
        piv = aug[i][i]
        if abs(piv) < eps:
            if abs(rhs) > eps:
                return ("无解", None)
            x[i] = 0.0
            continue
        x[i] = rhs / piv
    return ("唯一解", x)


def lu_decomposition(a: list[list[float]], eps: float = 1e-9) -> tuple[str, list[list[float]] | None, list[list[float]] | None, list[int] | None]:
    """部分主元 LU 分解：P*A=L*U。"""
    n = len(a)
    if n == 0 or any(len(row) != n for row in a):
        return ("维度不匹配", None, None, None)
    u = [row[:] for row in a]
    l = [[0.0] * n for _ in range(n)]
    perm = list(range(n))
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(u[r][k]))
        if abs(u[p][k]) < eps:
            return ("矩阵奇异，无法完成 LU 分解", None, None, None)
        if p != k:
            u[k], u[p] = u[p], u[k]
            perm[k], perm[p] = perm[p], perm[k]
            for j in range(k):
                l[k][j], l[p][j] = l[p][j], l[k][j]
        l[k][k] = 1.0
        for i in range(k + 1, n):
            l[i][k] = u[i][k] / u[k][k]
            for j in range(k, n):
                u[i][j] -= l[i][k] * u[k][j]
            u[i][k] = 0.0
    return ("分解成功", l, u, perm)


def lu_solve(a: list[list[float]], b: list[float], eps: float = 1e-9) -> tuple[str, list[float] | None]:
    """利用 LU 分解解 Ax=b。"""
    n = len(a)
    if n == 0 or len(b) != n:
        return ("维度不匹配", None)
    tag, l, u, perm = lu_decomposition(a, eps=eps)
    if tag != "分解成功" or l is None or u is None or perm is None:
        return (tag, None)
    pb = [float(b[perm[i]]) for i in range(n)]
    y = [0.0] * n
    for i in range(n):
        y[i] = pb[i] - sum(l[i][j] * y[j] for j in range(i))
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        rhs = y[i] - sum(u[i][j] * x[j] for j in range(i + 1, n))
        piv = u[i][i]
        if abs(piv) < eps:
            return ("矩阵奇异，无法回代", None)
        x[i] = rhs / piv
    return ("唯一解", x)


def build_system_by_abg(
    n: int,
    k: float,
    h: float,
    p: float,
    a0: float,
    length: float,
) -> tuple[list[list[float]], list[float], list[float], list[float], list[float]]:
    """
    用你给的三个系数组装三对角矩阵 A：
    alpha = (k*Ai)/dx^2 - (k*dAi_dx)/(2*dx)
    beta  = -2*(k*Ai)/dx^2 - h*P
    gamma = (k*Ai)/dx^2 + (k*dAi_dx)/(2*dx)
    """
    dx = length / (n + 1)
    d_ai_dx = -0.5 * a0 / length

    alpha_list: list[float] = []
    beta_list: list[float] = []
    gamma_list: list[float] = []

    a_mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        x_i = (i + 1) * dx
        ai = a0 * (1.0 - 0.5 * x_i / length)
        alpha = (k * ai) / (dx**2) - (k * d_ai_dx) / (2.0 * dx)
        beta = -2.0 * (k * ai) / (dx**2) - h * p
        gamma = (k * ai) / (dx**2) + (k * d_ai_dx) / (2.0 * dx)

        alpha_list.append(alpha)
        beta_list.append(beta)
        gamma_list.append(gamma)

        a_mat[i][i] = beta
        if i > 0:
            a_mat[i][i - 1] = alpha
        if i < n - 1:
            a_mat[i][i + 1] = gamma

    b_vec = [-125.0] * n
    return a_mat, b_vec, alpha_list, beta_list, gamma_list


def main() -> None:
    # 1. 参数设置
    n = 100
    k, h, p, a0, length = 200.0, 50.0, 0.1, 1e-4, 0.1
    T_base = 100.0
    T_inf = 25.0

    # 2. 组装原始矩阵
    # 注意：build_system_by_abg 里的 b_vec 初始值应为 -h*p*T_inf
    a_mat, b_vec, alpha_list, beta_list, gamma_list = build_system_by_abg(n, k, h, p, a0, length)

    # 3. 【关键步骤】边界修正
    # 左端 100度 注入
    b_vec[0] -= alpha_list[0] * T_base

    # 右端 绝热边界 处理
    a_mat[-1][-1] += gamma_list[-1]

    # 4. 求解
    g_tag, g_x = gaussian_elimination(a_mat, b_vec)

    # 5. 绘图处理 (补上起始点 T_base)
    if g_x is not None:
        dx = length / (n + 1)
        # 补上 x=0 的点，让曲线完整
        full_x = [0.0] + [(i + 1) * dx for i in range(n)]
        full_T = [T_base] + g_x

        plt.plot(full_x, full_T, label="Temperature Profile")
        plt.axhline(y=T_inf, color='r', linestyle='--', label="T_ambient")
        plt.xlabel("Position x (m)")
        plt.ylabel("Temperature (°C)")
        plt.legend()
        plt.show()

if __name__ == "__main__":
    main()

