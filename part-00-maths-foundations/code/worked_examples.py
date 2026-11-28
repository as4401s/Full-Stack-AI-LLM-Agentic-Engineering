"""
worked_examples.py - every small calculation in Chapter Zero (the maths foundations lesson).

What it does
    Repeats, with plain numpy, each worked example from the video, one section per part, so you can
    check every number on your own computer. The video quotes the numbers printed here.

What it needs
    Python 3 and numpy only. No network, no GPU, no other packages.

How to run
    python worked_examples.py            # prints all eight sections
    python worked_examples.py 5          # prints only section 5 (slopes and gradient descent)

What to expect
    Each section prints short lines such as "line: w=2, b=1, x=3 -> y=7".
    The expected output is saved next to this file in ../data/expected_output.txt.

Sections
    1 symbols, sums, powers, functions     5 slopes: derivatives and gradient descent
    2 powers, exponentials, logarithms     6 areas: integrals
    3 vectors, angles, sine and cosine     7 probability and statistics
    4 matrices, rotations, tensors, low rank   8 loss, information, optimisers, number formats and cost
"""
import sys
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def show(label, value):
    """Print one line: a short label and a value (numbers rounded to four decimals)."""
    if isinstance(value, np.ndarray):
        value = np.array2string(value, precision=4, suppress_small=True, separator=', ')
    elif isinstance(value, float):
        value = f"{value:.4f}" if (value == 0 or abs(value) >= 0.01) else f"{value:.3e}"
    print(f"{label}: {value}")


# ---------------------------------------------------------------------------------------------- 1
def section1():
    """Symbols, sums, powers and functions."""
    print("== 1. symbols, sums, powers, functions")
    x = np.array([2, 4, 6])
    show("sum of 2, 4, 6", int(x.sum()))                 # sigma: add them all up
    show("mean of 2, 4, 6", float(x.mean()))             # the sum divided by how many
    show("product of 1, 2, 3, 4", int(np.prod([1, 2, 3, 4])))   # pi: multiply them all
    show("2 to the power 3", 2 ** 3)
    show("10 to the power 2", 10 ** 2)
    show("square root of 9", float(np.sqrt(9)))
    show("2^3 * 2^2 = 2^5", (2 ** 3) * (2 ** 2))         # add the exponents
    show("(2^3)^2 = 2^6", (2 ** 3) ** 2)                 # multiply the exponents
    show("2 to the power 0", 2 ** 0)
    show("2 to the power -1", 2.0 ** -1)

    def f(v):
        """A function as a machine: three times the input, plus one."""
        return 3 * v + 1
    show("f(x) = 3x + 1, f(2)", f(2))
    show("f(x) = x*x, f(3)", 3 * 3)
    w, b, xx = 2, 1, 3                                    # the straight line y = w x + b
    show("line: w=2, b=1, x=3 -> y", w * xx + b)

    relu = lambda v: np.maximum(0.0, v)                   # keep positives, replace negatives by zero
    sigmoid = lambda v: 1.0 / (1.0 + np.exp(-v))          # squeeze any number into 0..1
    show("ReLU(-2), ReLU(3)", np.array([relu(-2.0), relu(3.0)]))
    show("sigmoid(0), sigmoid(2), sigmoid(-2)", sigmoid(np.array([0.0, 2.0, -2.0])))
    # one small neuron: inputs, weights, bias, then ReLU
    inputs, weights, bias = np.array([2.0, 3.0]), np.array([1.0, -1.0]), 0.5
    pre = float(inputs @ weights + bias)
    show("neuron: pre-activation 1*2 + (-1)*3 + 0.5", pre)
    show("neuron: after ReLU", float(relu(pre)))
    # pause example: a second neuron with weights (2, 1), inputs (3, -4) and bias 1
    pre2 = 2 * 3 + 1 * (-4) + 1
    show("pause example: neuron 2*3 + 1*(-4) + 1 after ReLU", float(relu(pre2)))


# ---------------------------------------------------------------------------------------------- 2
def section2():
    """Powers, exponentials and logarithms."""
    print("== 2. powers, exponentials, logarithms")
    show("2 to the power 10", 2 ** 10)
    show("e", float(np.e))
    show("e^0, e^1, e^2, e^-1", np.exp(np.array([0.0, 1.0, 2.0, -1.0])))
    for n in (1, 10, 100, 1000):                          # (1 + 1/n)^n creeps up to e
        show(f"(1 + 1/{n})^{n}", (1 + 1 / n) ** n)
    show("log2(8)", float(np.log2(8)))
    show("log10(1000)", float(np.log10(1000)))
    show("ln(e), ln(1)", np.array([np.log(np.e), np.log(1.0)]))
    show("ln(e^2)", float(np.log(np.exp(2.0))))
    show("log10(100 * 1000) = 2 + 3", float(np.log10(100 * 1000)))
    show("ln 2, ln 3, ln 6", np.log(np.array([2.0, 3.0, 6.0])))
    show("ln 2 + ln 3", float(np.log(2.0) + np.log(3.0)))
    show("log2(2^10)", float(np.log2(2.0 ** 10)))
    show("bits for a 1 in 2 chance", float(-np.log2(1 / 2)))
    show("bits for a 1 in 8 chance", float(-np.log2(1 / 8)))
    show("log2(10) = ln 10 / ln 2", float(np.log(10) / np.log(2)))
    tiny = np.float32(0.1)
    prod32 = np.float32(1.0)
    for _ in range(50):
        prod32 = np.float32(prod32 * tiny)
    show("0.1 multiplied 50 times, float32 (underflows to exactly)", str(float(prod32)))
    show("the same, as a sum of logs: 50 * ln(0.1)", float(50 * np.log(0.1)))
    show("log2(64) + log2(4) and log2(256)", np.array([np.log2(64) + np.log2(4), np.log2(256)]))
    show("ln of a one in a million chance", float(np.log(1e-6)))
    show("pause example: log2(8) + log2(4), and log2(32)", np.array([np.log2(8) + np.log2(4), np.log2(32)]))


# ---------------------------------------------------------------------------------------------- 3
def section3():
    """Vectors."""
    print("== 3. vectors")
    a, b = np.array([3.0, 1.0]), np.array([1.0, 2.0])
    show("a + b", a + b)
    show("2 * a", 2 * a)
    show("a - b", a - b)
    show("length of a = sqrt(10)", float(np.linalg.norm(a)))
    show("length of (3, 4)", float(np.linalg.norm([3.0, 4.0])))
    show("length of b = sqrt(5)", float(np.linalg.norm(b)))
    show("distance from a to b = sqrt(5)", float(np.linalg.norm(a - b)))
    show("dot a . b = 3*1 + 1*2", float(a @ b))
    show("dot (1,0) . (0,1)", float(np.array([1.0, 0.0]) @ np.array([0.0, 1.0])))
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    show("cosine of a and b", cos)
    show("angle in degrees", float(np.degrees(np.arccos(cos))))
    unit = a / np.linalg.norm(a)
    show("unit vector of a", unit)
    show("length of the unit vector", float(np.linalg.norm(unit)))
    u, v = np.array([1.0, 2.0]), np.array([2.0, -1.0])
    show("pause example: dot (1,2) . (2,-1)", float(u @ v))
    show("pause example: angle in degrees", float(np.degrees(np.arccos(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))))))


    # angles, sine and cosine (the unit circle)
    for deg in (0, 30, 45, 60, 90):
        r = np.radians(deg)                              # degrees to radians: times pi over 180
        show(f"angle {deg} degrees: radians, cosine, sine", np.array([r, np.cos(r), np.sin(r)]))
    show("180 degrees and 360 degrees in radians", np.array([np.radians(180), np.radians(360)]))
    show("90 and 270 degrees in radians (pi/2 and 3pi/2)", np.array([np.radians(90), np.radians(270)]))
    xs = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    show("sin(x) at 0, pi/2, pi, 3pi/2, 2pi (one full cycle)", np.round(np.sin(xs), 4) + 0.0)
    quarter = np.array([0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    show("sin(2x) at 0, pi/4, pi/2, 3pi/4, pi (a full cycle by pi: twice as fast)", np.round(np.sin(2 * quarter), 4) + 0.0)


# ---------------------------------------------------------------------------------------------- 4
def section4():
    """Matrices and tensors."""
    print("== 4. matrices and tensors")
    A = np.array([[1, 2, 3], [4, 5, 6]])
    show("shape of a 2 by 3 matrix", A.shape)
    show("row 2, column 3 (counting from one)", int(A[1, 2]))
    M, x = np.array([[1, 2], [3, 4]]), np.array([5, 6])
    show("matrix times vector", M @ x)
    show("same, as 5*column1 + 6*column2", 5 * M[:, 0] + 6 * M[:, 1])
    S = np.array([[0, 1], [1, 0]])
    show("M times S (swaps the columns)", M @ S)
    show("S times M (swaps the rows)", S @ M)
    show("transpose of the 2 by 3 matrix", A.T)
    show("shape of the transpose", A.T.shape)
    D = np.array([[2.0, 0.0], [0.0, 4.0]])
    show("inverse of diag(2, 4)", np.linalg.inv(D))
    show("D times its inverse", D @ np.linalg.inv(D))
    W = np.array([[1, 0, 2], [0, 1, 1]])
    xv, bv = np.array([1, 2, 3]), np.array([0.5, -1.0])
    show("linear layer W x", W @ xv)
    show("linear layer W x + b", W @ xv + bv)
    t = np.zeros((2, 3, 4))
    show("a batch of 2 sentences, 3 tokens, 4 numbers: shape", t.shape)
    show("how many numbers", int(t.size))
    show("rank (number of axes)", int(t.ndim))
    show("broadcast: [[1,2,3],[4,5,6]] + [10,20,30]", A + np.array([10, 20, 30]))
    show("reshape 2x3 to 3x2", A.reshape(3, 2))
    N, d = 4, 3
    Q, K = np.ones((N, d)), np.ones((N, d))
    show("attention scores Q K^T: shape for N=4, d=3", (Q @ K.T).shape)
    show("shape of (2x3)(3x2) product", (np.ones((2, 3)) @ np.ones((3, 2))).shape)
    show("pause example: (4x3)(3x5) shape", (np.ones((4, 3)) @ np.ones((3, 5))).shape)
    show("pause example: multiplications 4*3*5", 4 * 3 * 5)


    # rotations: a matrix that turns a vector without changing its length
    def rotation(deg):
        """The 2 by 2 matrix that turns a flat vector by deg degrees."""
        r = np.radians(deg)
        return np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    show("rotate (1, 0) by 90 degrees", np.round(rotation(90) @ np.array([1.0, 0.0]), 4))
    show("rotate (1, 0) by 30 degrees", rotation(30) @ np.array([1.0, 0.0]))
    show("rotate (0, 1) by 30 degrees", rotation(30) @ np.array([0.0, 1.0]))
    turned = rotation(90) @ np.array([3.0, 4.0])
    show("rotate (3, 4) by 90 degrees", np.round(turned, 4))
    show("length before and after the rotation", np.array([np.linalg.norm([3.0, 4.0]), np.linalg.norm(turned)]))
    q0, k0 = np.array([1.0, 0.0]), np.array([1.0, 0.0])
    for m, n in ((5, 3), (9, 7)):                         # rotate by 30 degrees per position
        dot = float((rotation(30 * m) @ q0) @ (rotation(30 * n) @ k0))
        show(f"positions {m} and {n}: dot product of the rotated vectors", dot)
    # waves for positions: a fast pair and a slow pair per position
    for p_ in range(4):
        fast = np.array([np.sin(p_), np.cos(p_)])
        slow = np.array([np.sin(p_ / 10), np.cos(p_ / 10)])
        show(f"position {p_}: fast (sin, cos) and slow (sin, cos)", np.concatenate([fast, slow]))
    # low rank: two thin matrices stand in for one big one
    col, row = np.array([[1], [2]]), np.array([[3, 4, 5]])
    show("column (2x1) times row (1x3)", col @ row)
    show("numbers to store: the big matrix and the two thin ones", np.array([6, 5]))
    show("a 768 by 768 matrix: numbers", 768 * 768)
    show("two thin matrices 768 by 8 and 8 by 768: numbers", 768 * 8 + 8 * 768)
    show("how many times fewer", (768 * 768) / (768 * 8 + 8 * 768))


# ---------------------------------------------------------------------------------------------- 5
def section5():
    """Derivatives, the gradient and gradient descent."""
    print("== 5. slopes: derivatives and gradient descent")
    f = lambda v: v ** 2
    for x2 in (3.0, 2.0, 1.1, 1.01, 1.001):               # the slope between x=1 and a nearby point
        show(f"slope of x^2 from 1 to {x2}", float((f(x2) - f(1.0)) / (x2 - 1.0)))
    show("derivative of x^2 at 3 is 2x", 2 * 3.0)
    g = lambda v: 3 * v ** 2 + 2 * v + 1
    show("f(x)=3x^2+2x+1, f'(2) = 6x+2", 6 * 2.0 + 2)
    show("numerical check (f(2.001)-f(2))/0.001", float((g(2.001) - g(2.0)) / 0.001))
    h = lambda v: (3 * v + 1) ** 2
    show("chain rule: d/dx (3x+1)^2 at x=1 is 2(3x+1)*3", 2 * (3 * 1.0 + 1) * 3)
    show("numerical check", float((h(1.001) - h(1.0)) / 0.001))
    show("product rule: x * x^2 -> 1*x^2 + x*2x at x=2", 1 * 2.0 ** 2 + 2.0 * 2 * 2.0)
    fxy = lambda x, y: x ** 2 + 3 * y ** 2
    show("f(x,y)=x^2+3y^2 at (1,2)", fxy(1.0, 2.0))
    show("gradient (2x, 6y) at (1,2)", np.array([2 * 1.0, 6 * 2.0]))
    sig = lambda v: 1 / (1 + np.exp(-v))
    show("sigmoid slope s(1-s) at 0", float(sig(0.0) * (1 - sig(0.0))))
    show("sigmoid slope s(1-s) at 2", float(sig(2.0) * (1 - sig(2.0))))
    # gradient descent on (w-3)^2: slope 2(w-3)
    for lr in (0.1, 1.0, 1.1):
        w, path = 0.0, [0.0]
        for _ in range(5):
            w = w - lr * 2 * (w - 3)
            path.append(w)
        show(f"gradient descent, learning rate {lr}: w after 0..5 steps", np.array(path))
        if lr == 0.1:
            show("loss (w-3)^2 along that path", (np.array(path) - 3.0) ** 2)
    # backpropagation through two weights: y_hat = w2 * (w1 * x)
    x, w1, w2, t = 1.0, 2.0, 3.0, 5.0
    hid = w1 * x
    yhat = w2 * hid
    loss = (yhat - t) ** 2
    dl_dy = 2 * (yhat - t)
    show("backprop: hidden, prediction, loss", np.array([hid, yhat, loss]))
    show("dL/dy_hat, dL/dw2 = dL/dy_hat * hidden", np.array([dl_dy, dl_dy * hid]))
    show("dL/dhidden = dL/dy_hat * w2, dL/dw1 = that * x", np.array([dl_dy * w2, dl_dy * w2 * x]))
    # one weight: y_hat = w x, loss (y_hat - t)^2 with x=2, w=3, t=4
    x, w, t = 2.0, 3.0, 4.0
    yhat = w * x
    grad = 2 * (yhat - t) * x
    show("one weight: prediction, loss, gradient", np.array([yhat, (yhat - t) ** 2, grad]))
    w2_ = w - 0.1 * grad
    show("after one step with learning rate 0.1: w, new loss", np.array([w2_, (w2_ * x - t) ** 2]))
    show("pause example: slope of x^2-4x+5 at 3 is 2x-4", 2 * 3.0 - 4)
    show("pause example: one step from 3 with learning rate 0.25", 3.0 - 0.25 * (2 * 3.0 - 4))


# ---------------------------------------------------------------------------------------------- 6
def section6():
    """Integrals as areas."""
    print("== 6. areas: integrals")
    show("area under y = x from 0 to 4 (a triangle)", 0.5 * 4 * 4)
    f = lambda v: v ** 2
    for n in (3, 6, 30, 1000):                            # left-corner rectangles on [0, 3]
        xs = np.arange(n) * (3.0 / n)
        show(f"x^2 on [0,3], {n} rectangles", float(np.sum(f(xs)) * 3.0 / n))
    show("exact: x^3/3 at 3 minus at 0", 3 ** 3 / 3 - 0)
    show("integral of 3x^2 + 2x from 1 to 2: [x^3 + x^2]", float((2 ** 3 + 2 ** 2) - (1 + 1)))
    show("integral of e^x from 0 to 1 = e - 1", float(np.e - 1))
    show("integral of 1/x from 1 to e = ln e", float(np.log(np.e)))
    show("uniform density 0.5 on [0,2]: total area", 0.5 * 2)
    show("chance of landing between 0.5 and 1.5", 0.5 * 1.0)
    xs = np.linspace(0, 1, 100001)
    show("density 2x on [0,1]: area (numerical)", float(np.trapz(2 * xs, xs)) if hasattr(np, "trapz") else float(np.trapezoid(2 * xs, xs)))
    ev = np.trapz(xs * 2 * xs, xs) if hasattr(np, "trapz") else np.trapezoid(xs * 2 * xs, xs)
    show("density 2x on [0,1]: average value, integral of x*2x", float(ev))
    show("pause example: integral of 3x^2 + x from 0 to 2 = 8 + 2", float(2 ** 3 + 0.5 * 2 ** 2))


# ---------------------------------------------------------------------------------------------- 7
def softmax(s):
    """Turn scores into shares that add up to one."""
    e = np.exp(s - np.max(s))
    return e / e.sum()


def section7():
    """Probability and statistics."""
    print("== 7. probability and statistics")
    show("a fair die: chance of an even number", 3 / 6)
    show("a fair die: chance of anything but a six", 1 - 1 / 6)
    show("a fair die: chance of a one or a two", 1 / 6 + 1 / 6)
    show("two marbles from 2 red + 3 blue: both red", 2 / 5 * 1 / 4)
    show("second red given the first was red", 1 / 4)
    show("two fair coins: both heads", 0.5 * 0.5)
    show("two fair coins: at least one head", 1 - 0.5 * 0.5)
    prev, sens, fpos = 0.01, 0.90, 0.05
    pos = prev * sens + (1 - prev) * fpos
    show("Bayes: ill and positive, healthy and positive", np.array([prev * sens, (1 - prev) * fpos]))
    show("Bayes: chance of a positive test", pos)
    show("Bayes: chance of illness given a positive test", prev * sens / pos)
    p = np.array([0.5, 0.3, 0.2])
    show("next-word shares (home, late, out) add up to", float(p.sum()))
    show("average roll of a fair die", float(np.arange(1, 7).mean()))
    show("variance and spread of a fair die", np.array([np.var(np.arange(1, 7)), np.std(np.arange(1, 7))]))
    data = np.array([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)
    show("data mean", float(data.mean()))
    show("data variance", float(data.var()))
    show("data spread (standard deviation)", float(data.std()))
    show("z-scores", (data - data.mean()) / data.std())
    show("bell curve height at the middle, spread 1", float(1 / np.sqrt(2 * np.pi)))
    erf = np.vectorize(__import__("math").erf)            # the area under the bell curve between -k and k spreads is erf(k / sqrt 2)
    show("bell curve: chance within one spread and within two spreads", erf(np.array([1.0, 2.0]) / np.sqrt(2)))
    s = np.array([2.0, 1.0, 0.0])
    show("softmax of 2, 1, 0", softmax(s))
    show("exponentials e^2, e^1, e^0", np.exp(s))
    show("their total", float(np.exp(s).sum()))
    show("temperature 0.5", softmax(s / 0.5))
    show("temperature 2", softmax(s / 2.0))
    sent = np.array([0.2, 0.1, 0.05, 0.4])
    show("sentence chance: product of four steps", float(np.prod(sent)))
    show("the same as a sum of logs", float(np.sum(np.log(sent))))
    pr = softmax(s)
    show("top-2 of the softmax, shares renormalised", pr[:2] / pr[:2].sum())
    show("cumulative shares (for top-p)", np.cumsum(pr))
    show("pause example: e^2 + e^0 (the total)", float(np.exp(2.0) + 1.0))
    show("pause example: softmax of 2, 0", softmax(np.array([2.0, 0.0])))


# ---------------------------------------------------------------------------------------------- 8
def section8():
    """Loss, information, optimisers, number formats and cost."""
    print("== 8. loss, information, optimisers, number formats and cost")
    pred, target = np.array([2.5, 0.0, 2.0]), np.array([3.0, -0.5, 2.0])
    show("errors", pred - target)
    show("mean squared error", float(np.mean((pred - target) ** 2)))
    show("mean absolute error", float(np.mean(np.abs(pred - target))))
    H = lambda p: float(abs(np.sum(p[p > 0] * np.log2(p[p > 0]))))   # bits (abs avoids a printed -0.0)
    show("entropy of a fair coin, bits", H(np.array([0.5, 0.5])))
    show("entropy of 0.5, 0.25, 0.25, bits", H(np.array([0.5, 0.25, 0.25])))
    show("entropy of 8 equal choices, bits", H(np.full(8, 1 / 8)))
    show("entropy of a certain outcome, bits", H(np.array([1.0, 0.0])))
    q = softmax(np.array([2.0, 1.0, 0.0]))
    show("cross-entropy when the model gives 0.6652 to the right word", float(-np.log(q[0])))
    show("cross-entropy when it gives 0.09", float(-np.log(q[2])))
    show("perplexity = e^loss for the first case", float(np.exp(-np.log(q[0]))))
    right = np.array([0.2, 0.1, 0.05, 0.4])
    ce = float(np.mean(-np.log(right)))
    show("average cross-entropy over the sentence", ce)
    show("perplexity of the sentence", float(np.exp(ce)))
    show("cross-entropy and perplexity for a 0.25 share", np.array([-np.log(0.25), np.exp(-np.log(0.25))]))
    show("pause example: cross-entropy and perplexity for a 0.5 share", np.array([-np.log(0.5), np.exp(-np.log(0.5))]))
    p, qq = np.array([0.5, 0.5]), np.array([0.9, 0.1])
    show("KL(p||q)", float(np.sum(p * np.log(p / qq))))
    show("KL(q||p)", float(np.sum(qq * np.log(qq / p))))
    show("entropy of p (nats) + KL = cross-entropy", np.array([-np.sum(p * np.log(p)), np.sum(p * np.log(p / qq)), -np.sum(p * np.log(qq))]))
    v = 0.0
    traj = []
    for _ in range(3):                                    # momentum with a steady gradient of 1
        v = 0.9 * v + 1.0
        traj.append(v)
    show("momentum with gradient 1: 1st, 2nd, 3rd step size", np.array(traj))
    g, b1, b2, eps = 2.0, 0.9, 0.999, 1e-8                # Adam, first step
    m, vv = (1 - b1) * g, (1 - b2) * g * g
    mh, vh = m / (1 - b1), vv / (1 - b2)
    show("Adam first step: m, v, corrected m, corrected v", np.array([m, vv, mh, vh]))
    show("Adam step size in units of the learning rate", float(mh / (np.sqrt(vh) + eps)))
    with np.errstate(over="ignore"):                      # the overflow is the point of this line
        show("float32 exp(100)", str(np.exp(np.float32(100.0))))
    sc = np.array([1000.0, 1001.0, 1002.0])
    show("stable softmax of 1000, 1001, 1002", softmax(sc))
    show("float16: 1 + 0.0004", float(np.float16(1.0) + np.float16(0.0004)))
    show("float16 spacing near one", f"{float(np.finfo(np.float16).eps):.6f}")
    show("float32 spacing near one", f"{float(np.finfo(np.float32).eps):.2e}")
    show("scores for 1000 tokens, then 2000 tokens", np.array([1000 ** 2, 2000 ** 2]))
    show("parameters in a 768 to 3072 layer (weights + bias)", 768 * 3072 + 3072)
    show("megabytes at 4 bytes each", (768 * 3072 + 3072) * 4 / 1e6)


SECTIONS = {1: section1, 2: section2, 3: section3, 4: section4, 5: section5, 6: section6, 7: section7, 8: section8}

if __name__ == "__main__":
    wanted = [int(a) for a in sys.argv[1:]] or sorted(SECTIONS)
    for k in wanted:
        SECTIONS[k]()
        print()
