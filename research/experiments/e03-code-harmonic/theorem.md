# The zero-harmonic theorem and the linear response to the code

[Summary](README.md) · [Conventions](../common/README.md)

Let $b_j=1$ for a light sector, $\theta_j=-\pi+(j+1/2)\pi/8$ and $H_1=\sum_j b_j e^{i\theta_j}/16$. Positive angles run
clockwise in the image. For a function $b(\theta)$ that is constant on each sector, integration over the sectors gives

$$\frac{1}{2\pi}\int b(\theta)e^{i\theta}\,d\theta=\operatorname{sinc}(\pi/16)\,H_1,\qquad \operatorname{sinc}(x)=\sin(x)/x.$$

## Theorem

For sixteen equal sectors with binary values, $H_1=0$ if and only if $b_j=b_{j+8}$ for all eight pairs.

**Proof.** Without the common phase factor, $H_1=0$ says that $P(\zeta)=0$ for $P(X)=\sum_j b_jX^j$ and a primitive 16th root
of unity $\zeta$. The minimal polynomial of $\zeta$ over the rationals is $X^8+1$: it is irreducible by Eisenstein's criterion
at the prime 2 after the shift $X\to X+1$. The remainder of $P$ modulo $X^8+1$ has the coefficients $b_j-b_{j+8}$, and it
vanishes at $\zeta$ only if it is zero, so all of them are zero. Conversely, opposite sectors point in opposite directions and
cancel. ∎

The enumeration in the [test](test_code_harmonic.py) finds exactly 256 such words among the 65 536, constants included.

**Consequence for one code track.** With a zero first harmonic, a marker alone cannot be told from the same marker turned by
180°. Global orientation from other markers, several tracks with different weights, or another number of positions change the
problem. This is not a lower bound on the error of the centre: the sensitivity of a particular estimator to the harmonic can
be zero.

No claim is made that the theorem is new in the mathematical literature.

## Linear response

Let $F(r)$ be the optical density of the plain ring after blur, $E$ the perturbation by the code, and $\pm r_k u$ opposite
points on the inner and outer contours. For a small translation $d$ the half-difference is, to first order,

$$F'(r_k)u^Td+\tfrac12[E(r_k u)-E(-r_k u)].$$

In the discrete version the matrix $A$ has the rows $F'(r_k)u^T$ and the vector $z$ is the second term. The minimum is at
$d=-(A^T W A)^{-1}A^T Wz$. In the continuous case with equal weights over the angle, $\langle uu^T\rangle=I/2$. With
$E_{1k}=\langle E(r_k u)e^{i\theta}\rangle$,

$$d_x+i d_y=-2\,\frac{\sum_k w_k F'(r_k)E_{1k}}{\sum_k w_k F'(r_k)^2}.$$

Opposite pairs remove the even harmonics; integration against the normal selects the first of the odd ones. For radially
symmetric optics, convolution keeps the number of the harmonic. For a Gaussian blur in particular, the radial operator on
harmonic $n$ has the kernel

$$K_n(r,\rho)=\frac{\rho}{\sigma^2}\exp[-(r^2+\rho^2)/(2\sigma^2)]\,I_{|n|}(r\rho/\sigma^2),$$

where $I_n$ is the modified Bessel function that appears in the angular integration of the exponential. All lengths here are
in pixels. For light arcs $E_{1k}=-\operatorname{sinc}(\pi/16)H_1\int_{r_1}^{r_2}K_1(r_k,\rho)\,d\rho$, and therefore
$d=gH_1$: the shift is one gain times the first harmonic. The derivatives at the two edges have opposite signs. Compensation
needs **weighted contributions** of equal size; equal distances from the band to the edges are not enough. The centroid of all
the ink follows another formula, with an area moment, and has no such compensation.

**What breaks the symmetry.** A square pixel keeps only rotations by 90° and can mix harmonics whose numbers differ by 4. A
phase that is not a multiple of a pixel, interpolation, tilt, deformation, a finite number of directions and rejection break
the symmetry further.

## How the two measurements use it

[linear_response.py](linear_response.py) takes one linear step from the true centre of an isolated marker, with the slopes of
the plain ring frozen, over all 893 words and four combinations of phase and roll.

[paired.py](paired.py) uses the real scalar $g=\mathrm{Re}\sum\bar x y/\sum |x|^2$, where $x$ is $H_1$ turned by the roll of
the frame and $y$ the centre error in pixels. The explained share of the energy, $1-\sum|y-gx|^2/\sum|y|^2$, is computed on
the same data without subtracting a mean. This is an optimistic check of the form of the dependence. It does not show that a
correction would help on new frames.
