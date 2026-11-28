# Chapter 0 - Maths foundations

Video: [VIDEO LINK, to be added when the video is published]

**Learning goal:** gather, in one place, every piece of maths the rest of the course uses, and meet each piece the same way: a question, an everyday picture, the formula in symbols with every part named in plain words, one worked example with small numbers, and a one-line takeaway. After this chapter, a formula in any later lesson is an old friend.

This chapter comes before lesson 1 and assumes basic coding skills and a little familiarity with machine learning. Every idea is introduced before it is used, and every number the video calculates by hand is reproduced by `code/worked_examples.py`.

## What the chapter covers

The video has eight parts. Each part ends with a pause-and-try question and a short recap.

1. **Symbols, sums and functions.** The sum sign and the product sign, a function as a number machine, the straight line, the two bends called ReLU and the sigmoid, and a tiny neuron built from them.
2. **Powers and logarithms.** Powers and their rules, the number e, the exponential curve, logarithms as powers in reverse, the two rules of logarithms, counting halvings in bits, and why logarithms keep tiny chances safe.
3. **Vectors, angles and waves.** A vector as a list of numbers, adding, stretching and subtracting, length, the dot product, the cosine and the unit vector, then angles, sine and cosine on the unit circle and waves of different speeds.
4. **Matrices and tensors.** A matrix as a table, a matrix times a vector, a matrix times a matrix, shapes that fit, the transpose, identity and inverse, rotations, waves as position codes, the linear layer, tensors and shapes, broadcasting, reshaping, low-rank matrices, and a preview of attention scores.
5. **Slopes.** The slope of a line and of a curve, the derivative, rules for slopes, the chain rule and the product rule, the gradient, gradient descent with its learning rate, one real step, and backpropagation.
6. **Areas.** The area under a curve, slicing into rectangles, the integral, the shortcut of running the derivative backward, and areas as chances.
7. **Chance.** Probability, combining chances, Bayes rule, distributions, the expected value, variance and spread, the z-score, the bell curve, the softmax with temperature, top-k and top-p, and the chance of a sentence.
8. **Measuring and learning.** Loss, entropy, cross-entropy, perplexity, divergence, momentum, Adam, number formats and the stable softmax, and counting parameters, memory and attention scores.

The next lesson, lesson 1, starts the Python engineering that every later project builds on.

## Where each part returns in the course

| Part of this chapter | Where the course uses it |
|---|---|
| 1 and 2: sums, bends, logarithms | neurons, losses and probabilities (lessons 2 and 3) |
| 3: vectors, dot products, angles, waves | embeddings, positions and attention scores (lessons 5 and 6) |
| 4: matrices, rotations and tensors | the shape of every layer, and attention in one product |
| 5: slopes and gradient descent | the training loop |
| 6: areas and densities | chances over text, and random starting values |
| 7: chance and softmax | next-word prediction, sampling and attention weights |
| 8: loss, perplexity, optimisers | measuring and training language models |

## Folder map

| Path | What it holds |
|---|---|
| `code/worked_examples.py` | Reproduces every small number calculated by hand in the video, one section per part (runs with NumPy alone, with a few seconds of setup) |
| `data/expected_output.txt` | The printed output of `worked_examples.py`, saved from the recorded run |

## Run plan

| Mode | What | Cost |
|---|---|---|
| Your own laptop or desktop with Python 3.9+ and NumPy | `worked_examples.py` (finishes in a fraction of a second) | free |

## Run it

From the `code/` folder:

```bash
python worked_examples.py          # prints all eight sections
python worked_examples.py 5        # prints only section 5 (slopes and gradient descent)
```

Each line starts with a short label from the video and ends with the value. Compare your screen with the output below; every number the video quotes appears here. Try changing the numbers inside a section and predicting the new output before you run it.

## Expected output

```text
== 1. symbols, sums, powers, functions
sum of 2, 4, 6: 12
mean of 2, 4, 6: 4.0000
product of 1, 2, 3, 4: 24
2 to the power 3: 8
10 to the power 2: 100
square root of 9: 3.0000
2^3 * 2^2 = 2^5: 32
(2^3)^2 = 2^6: 64
2 to the power 0: 1
2 to the power -1: 0.5000
f(x) = 3x + 1, f(2): 7
f(x) = x*x, f(3): 9
line: w=2, b=1, x=3 -> y: 7
ReLU(-2), ReLU(3): [0., 3.]
sigmoid(0), sigmoid(2), sigmoid(-2): [0.5   , 0.8808, 0.1192]
neuron: pre-activation 1*2 + (-1)*3 + 0.5: -0.5000
neuron: after ReLU: 0.0000
pause example: neuron 2*3 + 1*(-4) + 1 after ReLU: 3.0000

== 2. powers, exponentials, logarithms
2 to the power 10: 1024
e: 2.7183
e^0, e^1, e^2, e^-1: [1.    , 2.7183, 7.3891, 0.3679]
(1 + 1/1)^1: 2.0000
(1 + 1/10)^10: 2.5937
(1 + 1/100)^100: 2.7048
(1 + 1/1000)^1000: 2.7169
log2(8): 3.0000
log10(1000): 3.0000
ln(e), ln(1): [1., 0.]
ln(e^2): 2.0000
log10(100 * 1000) = 2 + 3: 5.0000
ln 2, ln 3, ln 6: [0.6931, 1.0986, 1.7918]
ln 2 + ln 3: 1.7918
log2(2^10): 10.0000
bits for a 1 in 2 chance: 1.0000
bits for a 1 in 8 chance: 3.0000
log2(10) = ln 10 / ln 2: 3.3219
0.1 multiplied 50 times, float32 (underflows to exactly): 0.0
the same, as a sum of logs: 50 * ln(0.1): -115.1293
log2(64) + log2(4) and log2(256): [8., 8.]
ln of a one in a million chance: -13.8155
pause example: log2(8) + log2(4), and log2(32): [5., 5.]

== 3. vectors
a + b: [4., 3.]
2 * a: [6., 2.]
a - b: [ 2., -1.]
length of a = sqrt(10): 3.1623
length of (3, 4): 5.0000
length of b = sqrt(5): 2.2361
distance from a to b = sqrt(5): 2.2361
dot a . b = 3*1 + 1*2: 5.0000
dot (1,0) . (0,1): 0.0000
cosine of a and b: 0.7071
angle in degrees: 45.0000
unit vector of a: [0.9487, 0.3162]
length of the unit vector: 1.0000
pause example: dot (1,2) . (2,-1): 0.0000
pause example: angle in degrees: 90.0000
angle 0 degrees: radians, cosine, sine: [0., 1., 0.]
angle 30 degrees: radians, cosine, sine: [0.5236, 0.866 , 0.5   ]
angle 45 degrees: radians, cosine, sine: [0.7854, 0.7071, 0.7071]
angle 60 degrees: radians, cosine, sine: [1.0472, 0.5   , 0.866 ]
angle 90 degrees: radians, cosine, sine: [1.5708, 0.    , 1.    ]
180 degrees and 360 degrees in radians: [3.1416, 6.2832]
90 and 270 degrees in radians (pi/2 and 3pi/2): [1.5708, 4.7124]
sin(x) at 0, pi/2, pi, 3pi/2, 2pi (one full cycle): [ 0.,  1.,  0., -1.,  0.]
sin(2x) at 0, pi/4, pi/2, 3pi/4, pi (a full cycle by pi: twice as fast): [ 0.,  1.,  0., -1.,  0.]

== 4. matrices and tensors
shape of a 2 by 3 matrix: (2, 3)
row 2, column 3 (counting from one): 6
matrix times vector: [17, 39]
same, as 5*column1 + 6*column2: [17, 39]
M times S (swaps the columns): [[2, 1],
 [4, 3]]
S times M (swaps the rows): [[3, 4],
 [1, 2]]
transpose of the 2 by 3 matrix: [[1, 4],
 [2, 5],
 [3, 6]]
shape of the transpose: (3, 2)
inverse of diag(2, 4): [[0.5 , 0.  ],
 [0.  , 0.25]]
D times its inverse: [[1., 0.],
 [0., 1.]]
linear layer W x: [7, 5]
linear layer W x + b: [7.5, 4. ]
a batch of 2 sentences, 3 tokens, 4 numbers: shape: (2, 3, 4)
how many numbers: 24
rank (number of axes): 3
broadcast: [[1,2,3],[4,5,6]] + [10,20,30]: [[11, 22, 33],
 [14, 25, 36]]
reshape 2x3 to 3x2: [[1, 2],
 [3, 4],
 [5, 6]]
attention scores Q K^T: shape for N=4, d=3: (4, 4)
shape of (2x3)(3x2) product: (2, 2)
pause example: (4x3)(3x5) shape: (4, 5)
pause example: multiplications 4*3*5: 60
rotate (1, 0) by 90 degrees: [0., 1.]
rotate (1, 0) by 30 degrees: [0.866, 0.5  ]
rotate (0, 1) by 30 degrees: [-0.5  ,  0.866]
rotate (3, 4) by 90 degrees: [-4.,  3.]
length before and after the rotation: [5., 5.]
positions 5 and 3: dot product of the rotated vectors: 0.5000
positions 9 and 7: dot product of the rotated vectors: 0.5000
position 0: fast (sin, cos) and slow (sin, cos): [0., 1., 0., 1.]
position 1: fast (sin, cos) and slow (sin, cos): [0.8415, 0.5403, 0.0998, 0.995 ]
position 2: fast (sin, cos) and slow (sin, cos): [ 0.9093, -0.4161,  0.1987,  0.9801]
position 3: fast (sin, cos) and slow (sin, cos): [ 0.1411, -0.99  ,  0.2955,  0.9553]
column (2x1) times row (1x3): [[ 3,  4,  5],
 [ 6,  8, 10]]
numbers to store: the big matrix and the two thin ones: [6, 5]
a 768 by 768 matrix: numbers: 589824
two thin matrices 768 by 8 and 8 by 768: numbers: 12288
how many times fewer: 48.0000

== 5. slopes: derivatives and gradient descent
slope of x^2 from 1 to 3.0: 4.0000
slope of x^2 from 1 to 2.0: 3.0000
slope of x^2 from 1 to 1.1: 2.1000
slope of x^2 from 1 to 1.01: 2.0100
slope of x^2 from 1 to 1.001: 2.0010
derivative of x^2 at 3 is 2x: 6.0000
f(x)=3x^2+2x+1, f'(2) = 6x+2: 14.0000
numerical check (f(2.001)-f(2))/0.001: 14.0030
chain rule: d/dx (3x+1)^2 at x=1 is 2(3x+1)*3: 24.0000
numerical check: 24.0090
product rule: x * x^2 -> 1*x^2 + x*2x at x=2: 12.0000
f(x,y)=x^2+3y^2 at (1,2): 13.0000
gradient (2x, 6y) at (1,2): [ 2., 12.]
sigmoid slope s(1-s) at 0: 0.2500
sigmoid slope s(1-s) at 2: 0.1050
gradient descent, learning rate 0.1: w after 0..5 steps: [0.    , 0.6   , 1.08  , 1.464 , 1.7712, 2.017 ]
loss (w-3)^2 along that path: [9.    , 5.76  , 3.6864, 2.3593, 1.5099, 0.9664]
gradient descent, learning rate 1.0: w after 0..5 steps: [0., 6., 0., 6., 0., 6.]
gradient descent, learning rate 1.1: w after 0..5 steps: [ 0.    ,  6.6   , -1.32  ,  8.184 , -3.2208, 10.465 ]
backprop: hidden, prediction, loss: [2., 6., 1.]
dL/dy_hat, dL/dw2 = dL/dy_hat * hidden: [2., 4.]
dL/dhidden = dL/dy_hat * w2, dL/dw1 = that * x: [6., 6.]
one weight: prediction, loss, gradient: [6., 4., 8.]
after one step with learning rate 0.1: w, new loss: [2.2 , 0.16]
pause example: slope of x^2-4x+5 at 3 is 2x-4: 2.0000
pause example: one step from 3 with learning rate 0.25: 2.5000

== 6. areas: integrals
area under y = x from 0 to 4 (a triangle): 8.0000
x^2 on [0,3], 3 rectangles: 5.0000
x^2 on [0,3], 6 rectangles: 6.8750
x^2 on [0,3], 30 rectangles: 8.5550
x^2 on [0,3], 1000 rectangles: 8.9865
exact: x^3/3 at 3 minus at 0: 9.0000
integral of 3x^2 + 2x from 1 to 2: [x^3 + x^2]: 10.0000
integral of e^x from 0 to 1 = e - 1: 1.7183
integral of 1/x from 1 to e = ln e: 1.0000
uniform density 0.5 on [0,2]: total area: 1.0000
chance of landing between 0.5 and 1.5: 0.5000
density 2x on [0,1]: area (numerical): 1.0000
density 2x on [0,1]: average value, integral of x*2x: 0.6667
pause example: integral of 3x^2 + x from 0 to 2 = 8 + 2: 10.0000

== 7. probability and statistics
a fair die: chance of an even number: 0.5000
a fair die: chance of anything but a six: 0.8333
a fair die: chance of a one or a two: 0.3333
two marbles from 2 red + 3 blue: both red: 0.1000
second red given the first was red: 0.2500
two fair coins: both heads: 0.2500
two fair coins: at least one head: 0.7500
Bayes: ill and positive, healthy and positive: [0.009 , 0.0495]
Bayes: chance of a positive test: 0.0585
Bayes: chance of illness given a positive test: 0.1538
next-word shares (home, late, out) add up to: 1.0000
average roll of a fair die: 3.5000
variance and spread of a fair die: [2.9167, 1.7078]
data mean: 5.0000
data variance: 4.0000
data spread (standard deviation): 2.0000
z-scores: [-1.5, -0.5, -0.5, -0.5,  0. ,  0. ,  1. ,  2. ]
bell curve height at the middle, spread 1: 0.3989
bell curve: chance within one spread and within two spreads: [0.6827, 0.9545]
softmax of 2, 1, 0: [0.6652, 0.2447, 0.09  ]
exponentials e^2, e^1, e^0: [7.3891, 2.7183, 1.    ]
their total: 11.1073
temperature 0.5: [0.8668, 0.1173, 0.0159]
temperature 2: [0.5065, 0.3072, 0.1863]
sentence chance: product of four steps: 4.000e-04
the same as a sum of logs: -7.8240
top-2 of the softmax, shares renormalised: [0.7311, 0.2689]
cumulative shares (for top-p): [0.6652, 0.91  , 1.    ]
pause example: e^2 + e^0 (the total): 8.3891
pause example: softmax of 2, 0: [0.8808, 0.1192]

== 8. loss, information, optimisers, number formats and cost
errors: [-0.5,  0.5,  0. ]
mean squared error: 0.1667
mean absolute error: 0.3333
entropy of a fair coin, bits: 1.0000
entropy of 0.5, 0.25, 0.25, bits: 1.5000
entropy of 8 equal choices, bits: 3.0000
entropy of a certain outcome, bits: 0.0000
cross-entropy when the model gives 0.6652 to the right word: 0.4076
cross-entropy when it gives 0.09: 2.4076
perplexity = e^loss for the first case: 1.5032
average cross-entropy over the sentence: 1.9560
perplexity of the sentence: 7.0711
cross-entropy and perplexity for a 0.25 share: [1.3863, 4.    ]
pause example: cross-entropy and perplexity for a 0.5 share: [0.6931, 2.    ]
KL(p||q): 0.5108
KL(q||p): 0.3681
entropy of p (nats) + KL = cross-entropy: [0.6931, 0.5108, 1.204 ]
momentum with gradient 1: 1st, 2nd, 3rd step size: [1.  , 1.9 , 2.71]
Adam first step: m, v, corrected m, corrected v: [0.2  , 0.004, 2.   , 4.   ]
Adam step size in units of the learning rate: 1.0000
float32 exp(100): inf
stable softmax of 1000, 1001, 1002: [0.09  , 0.2447, 0.6652]
float16: 1 + 0.0004: 1.0000
float16 spacing near one: 0.000977
float32 spacing near one: 1.19e-07
scores for 1000 tokens, then 2000 tokens: [1000000, 4000000]
parameters in a 768 to 3072 layer (weights + bias): 2362368
megabytes at 4 bytes each: 9.4495
```

## Notes

- Numbers are rounded to four decimals when printed, so the video quotes four decimals (for example 0.6652 for the first share of the softmax in part 7).
- The sections follow the video's parts, so a question about one part can be answered by reading one section.
- `worked_examples.py` opens with a plain-language header, and every step has a short comment saying what it does and why.
