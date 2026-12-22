import math
import sys


def exact(x):
    return x * math.sin(x) + math.cos(x)


def f(x, u):
    y, z = u
    return z, 2 * math.cos(x) - y


def shift(u, k, h):
    return tuple(ui + h * ki for ui, ki in zip(u, k))


def rk4_step(x, u, h):
    k1 = f(x, u)
    k2 = f(x + h/2, shift(u, k1, h/2))
    k3 = f(x + h/2, shift(u, k2, h/2))
    k4 = f(x + h, shift(u, k3, h))
    return tuple(u[j] + h/6 * (k1[j] + 2*k2[j] + 2*k3[j] + k4[j])
                 for j in range(2))


def solve(h, method):
    n = round(1 / h)
    if n < 4 or not math.isclose(n*h, 1, abs_tol=1e-12):
        raise ValueError("Шаг должен делить [0, 1] минимум на 4 части")
    u = [(1.0, 0.0)]
    for i in range(n):
        x = i*h
        if method == "Euler":
            next_u = shift(u[i], f(x, u[i]), h)
        elif method == "RK4" or i < 3:
            next_u = rk4_step(x, u[i], h)
        else:
            # Явный метод Адамса 4-го порядка.
            g0, g1, g2, g3 = (f((i-j)*h, u[i-j]) for j in range(4))
            next_u = tuple(u[i][j] + h/24 *
                           (55*g0[j] - 59*g1[j] + 37*g2[j] - 9*g3[j])
                           for j in range(2))
        u.append(next_u)
    return [v[0] for v in u]


def rows(h, method, p):
    coarse = solve(h, method)
    fine = solve(h/2, method)
    for i, yh in enumerate(coarse):
        x = i*h
        yfine = fine[2*i]
        delta = abs(yfine - exact(x))
        rr = abs(yfine - yh) / (2**p - 1)
        yield x, yh, yfine, exact(x), delta, rr


if __name__ == "__main__":
    h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
    for method, p in [("Euler", 1), ("RK4", 4), ("Adams", 4)]:
        print(method, "h =", h, "h/2 =", h/2)
        print("x          y(h)         y(h/2)      exact        error        RR")
        for x, yh, yf, ye, err, rr in rows(h, method, p):
            print(f"{x:4.2f} {yh:13.10f} {yf:13.10f} {ye:13.10f}"
                  f" {err:12.5e} {rr:12.5e}")
