import math
import sys

A, B = 1.0, 2.0
YA, YB = math.exp(-1), math.exp(-2)/2


def exact(x):
    return math.exp(-x)/x


def f(x, y, z):
    return y - 2*z/x


def trajectory(h, slope):
    n = round((B-A)/h)
    if n < 2 or not math.isclose(n*h, B-A, abs_tol=1e-12):
        raise ValueError("Шаг должен делить [1, 2] минимум на 2 части")
    y, z = YA, slope
    values = [y]
    for i in range(n):
        x = A + i*h
        k1, l1 = z, f(x, y, z)
        k2 = z + h*l1/2
        l2 = f(x+h/2, y+h*k1/2, k2)
        k3 = z + h*l2/2
        l3 = f(x+h/2, y+h*k2/2, k3)
        k4 = z + h*l3
        l4 = f(x+h, y+h*k3, k4)
        y += h/6*(k1 + 2*k2 + 2*k3 + k4)
        z += h/6*(l1 + 2*l2 + 2*l3 + l4)
        values.append(y)
    return values


def shooting(h):
    s0, s1 = 0.0, -1.0
    r0 = trajectory(h, s0)[-1] - YB
    r1 = trajectory(h, s1)[-1] - YB
    slope = s1 - r1*(s1-s0)/(r1-r0)
    return trajectory(h, slope), slope, r0, r1


def finite_differences(h):
    n = round((B-A)/h)
    if n < 2 or not math.isclose(n*h, B-A, abs_tol=1e-12):
        raise ValueError("Шаг должен делить [1, 2] минимум на 2 части")
    p, q = [0.0]*n, [0.0]*n
    q[0] = YA
    for i in range(1, n):
        x = A + i*h
        a, b, c = 1-h/x, -2-h*h, 1+h/x
        denom = b + a*p[i-1]
        p[i] = -c/denom
        q[i] = -a*q[i-1]/denom
    y = [0.0]*(n+1)
    y[n] = YB
    for i in range(n-1, -1, -1):
        y[i] = p[i]*y[i+1] + q[i]
    return y


def rows(h, method, p):
    coarse = method(h)
    fine = method(h/2)
    for i, yh in enumerate(coarse):
        x = A + i*h
        yf = fine[2*i]
        yield x, yh, yf, exact(x), abs(yf-exact(x)), abs(yf-yh)/(2**p-1)


if __name__ == "__main__":
    h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
    for step in (h, h/2):
        values, slope, r0, r1 = shooting(step)
        print(f"h={step:g}, slope={slope:.10f}, r0={r0:.10f},"
              f" r1={r1:.10f}, residual={values[-1]-YB:.3e}")
    for name, method, p in [("Shooting", lambda h: shooting(h)[0], 4),
                            ("Finite differences", finite_differences, 2)]:
        print(name, "h =", h, "h/2 =", h/2)
        print("x          y(h)         y(h/2)      exact        error        RR")
        for x, yh, yf, ye, err, rr in rows(h, method, p):
            print(f"{x:4.2f} {yh:13.10f} {yf:13.10f} {ye:13.10f}"
                  f" {err:12.5e} {rr:12.5e}")
